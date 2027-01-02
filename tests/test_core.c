#include "monokernel.h"
#include "mk_pause.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
            return 1; \
        } \
    } while (0)

static void build_test_map(MK_World *w) {
    /* Full cover bunker wall across y=20 with a doorway at x=20..22 */
    for (uint32_t x = 10u; x <= 30u; ++x) {
        if (x < 20u || x > 22u) {
            mk_set_tile(w, x, 20u, MK_TILE_HIGH_COVER);
        }
    }
    /* Low cover barricade at y=16 (blocks movement, grants half cover, allows sight!) */
    for (uint32_t x = 14u; x <= 18u; ++x) {
        mk_set_tile(w, x, 16u, MK_TILE_LOW_COVER);
    }
    /* Elevated sniper platform (2.8m high -> eye sees OVER a 2.4m wall!) */
    for (uint32_t y = 12u; y <= 14u; ++y) {
        for (uint32_t x = 25u; x <= 27u; ++x) {
            mk_set_tile_height(w, x, y, 2.8f);
        }
    }
    /* Difficult rubble patch */
    for (uint32_t x = 24u; x <= 26u; ++x) {
        mk_set_tile(w, x, 10u, MK_TILE_DIFFICULT | MK_TILE_WALKABLE);
    }
}

static int test_struct_packing_and_arena(void) {
    MK_Config cfg = { 1024u, 64u, 64u, 32u, 32u, 2.0f, 1024u, MK_MODE_REALTIME };
    size_t req;
    void *mem;
    MK_World w;

    CHECK(sizeof(MK_Instance) == 32u, "3D MK_Instance must be exactly 32 bytes (two vec4s)");
    CHECK(sizeof(MK_Event) == 16u, "MK_Event must be exactly 16 bytes");

    req = mk_required_bytes(&cfg, 1);
    CHECK(req > 0u, "mk_required_bytes must be non-zero");
    mem = malloc(req);
    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 1), "mk_world_init failed");
    CHECK(w.arena_used <= w.arena_size, "arena overflow");
    CHECK(((uintptr_t)w.px % MK_CACHE_LINE) == 0u, "px must be 64-byte aligned");
    CHECK(((uintptr_t)w.pz % MK_CACHE_LINE) == 0u, "pz must be 64-byte aligned");
    CHECK(((uintptr_t)w.instances % MK_CACHE_LINE) == 0u, "instances must be 64-byte aligned");

    mk_clear_dirty_atlas_bits(&w);
    CHECK(w.stats.dirty_tiles == 0u, "dirty_tiles should be 0 after clear");
    mk_set_tile_height(&w, 12u, 12u, 1.5f);
    CHECK(mk_bitset_test(w.atlas_dirty_bits, 12u * 64u + 12u) == 1, "height mutation must mark dirty bit");
    CHECK(fabsf(mk_sample_ground_z(&w, 12.4f, 12.4f) - 1.5f) < 1e-5f, "ground elevation mismatch");

    free(mem);
    return 0;
}

static int test_3d_camera_orbit_frustum_and_pick(void) {
    MK_Camera3D cam;
    float hit[3], orig_target[3] = { 18.0f, 15.0f, 0.4f };

    mk_cam_init_default(&cam, orig_target[0], orig_target[1], orig_target[2], 16.0f / 9.0f);

    /* Center ray pick must recover camera target on plane z = target.z */
    CHECK(mk_cam_pick_ground(&cam, 0.0f, 0.0f, orig_target[2], hit), "center pick failed");
    CHECK(fabsf(hit[0] - orig_target[0]) < 1e-2f && fabsf(hit[1] - orig_target[1]) < 1e-2f,
          "center pick must hit camera target");

    /* Target is visible; far point behind camera is frustum-culled */
    CHECK(mk_frustum_sphere_visible(&cam, 18.0f, 15.0f, 0.4f, 0.5f) == 1, "target must be visible");
    CHECK(mk_frustum_sphere_visible(&cam, cam.eye[0] - cam.forward[0] * 10.0f,
                                    cam.eye[1] - cam.forward[1] * 10.0f,
                                    cam.eye[2] - cam.forward[2] * 10.0f, 0.5f) == 0,
          "behind-camera sphere must be frustum-culled");

    /* Rotate 180 deg and verify center pick still hits target while eye flips opposite */
    {
        float ex0 = cam.eye[0];
        mk_cam_orbit(&cam, MK_PI_F, -0.25f);
        CHECK(cam.eye[0] < orig_target[0] && ex0 > orig_target[0], "180-deg orbit must flip eye X");
        CHECK(mk_cam_pick_ground(&cam, 0.0f, 0.0f, orig_target[2], hit), "rotated pick failed");
        CHECK(fabsf(hit[0] - orig_target[0]) < 1e-2f && fabsf(hit[1] - orig_target[1]) < 1e-2f,
              "rotated pick must still hit target");
    }

    /* Camera-relative pan keeps target inside map bounds */
    mk_cam_pan_local(&cam, 3.0f, 2.0f, 40.0f, 40.0f);
    CHECK(fabsf(cam.target[0] - orig_target[0]) + fabsf(cam.target[1] - orig_target[1]) > 1.0f,
          "pan must translate target");
    return 0;
}

static int test_cover_elevation_los_and_fow(void) {
    MK_Config cfg = { 256u, 64u, 64u, 32u, 32u, 2.0f, 256u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 1);
    void *mem = malloc(req);
    MK_World w;
    uint32_t squad, enemy_behind_wall, enemy_behind_low;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 1), "init failed");
    build_test_map(&w);

    squad = mk_spawn_entity(&w, 16.5f, 15.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 12.0f,
                            MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    enemy_behind_wall = mk_spawn_entity(&w, 16.5f, 23.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 50.0f, 0.0f,
                                        MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    enemy_behind_low  = mk_spawn_entity(&w, 16.5f, 17.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 50.0f, 0.0f,
                                        MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);

    mk_cam_init_default(&w.cam, 16.5f, 18.0f, 0.0f, 16.0f / 9.0f);
    mk_step_fused_soa(&w, 1.0f / 60.0f);

    CHECK((w.flags[squad] & MK_ENT_IN_COVER) != 0u, "squad adjacent to low cover must get IN_COVER");
    CHECK((w.flags[squad] & MK_ENT_FULL_COVER) == 0u, "low cover alone must NOT set FULL_COVER");
    CHECK((w.flags[enemy_behind_low] & MK_ENT_VISIBLE) != 0u, "enemy behind LOW cover must be visible");
    CHECK((w.flags[enemy_behind_wall] & MK_ENT_VISIBLE) == 0u, "enemy behind HIGH cover must be occluded");
    CHECK(w.stats.instances_emitted == 2u, "only squad + visible enemy should emit 3D instances");

    /* Elevated sniper deck (z=2.8 -> eye_z=4.25 > wall top 2.4) sees OVER the bunker wall! */
    mk_spawn_entity(&w, 26.5f, 13.5f, 2.8f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 16.0f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    mk_step_fused_soa(&w, 1.0f / 60.0f);
    CHECK((w.flags[enemy_behind_wall] & MK_ENT_VISIBLE) != 0u, "high ground must see over lower wall");

    free(mem);
    return 0;
}

static int test_directional_cover_and_lean(void) {
    MK_Config cfg = { 64u, 16u, 16u, 8u, 8u, 2.0f, 64u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    MK_ShotPreview pv;
    uint32_t attacker, target;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "directional cover init failed");
    for (uint32_t y = 0u; y < 16u; ++y) {
        for (uint32_t x = 0u; x < 16u; ++x) mk_set_tile(&w, x, y, MK_TILE_WALKABLE);
    }
    attacker = mk_spawn_entity(&w, 7.5f, 7.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 12.0f,
                               MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    target = mk_spawn_entity(&w, 9.5f, 7.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 12.0f,
                             MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 0u);
    w.cold[attacker].weapon_range = 20.0f;

    /* One full-cover tile blocks the direct ray but can be leaned around. */
    mk_set_tile(&w, 8u, 7u, MK_TILE_HIGH_COVER);
    CHECK(mk_cover_direction_mask(&w, 9, 7) == MK_COVER_WEST,
          "cover mask must identify the western protected edge");
    CHECK(mk_calc_shot_preview(&w, attacker, target, &pv), "single full-cover tile must allow lean-out fire");
    CHECK(pv.has_los && pv.lean_dir != 0 && fabsf(pv.muzzle_y - 7.5f) > 0.50f,
          "lean-out must move the real shot origin sideways");
    CHECK(pv.cover_tier == 2 && pv.cover_dir == 1,
          "target's western full cover must remain directional after leaning");

    /* Extending the wall removes both lean routes: no shooting through full cover. */
    mk_set_tile(&w, 8u, 6u, MK_TILE_HIGH_COVER);
    mk_set_tile(&w, 8u, 8u, MK_TILE_HIGH_COVER);
    CHECK(!mk_calc_shot_preview(&w, attacker, target, &pv) && !pv.has_los,
          "long full cover must block direct and lean fire");

    /* Attacking from the north flanks the western wall instead of hitting it. */
    w.px[attacker] = 9.5f; w.py[attacker] = 10.5f;
    CHECK(mk_calc_shot_preview(&w, attacker, target, &pv), "flank shot around full cover must be valid");
    CHECK(pv.has_los && pv.lean_dir == 0 && pv.cover_tier == 0 && pv.flanked == 1 && pv.cover_dir == -1,
          "full cover must not protect every direction");

    /* Low cover never blocks the ray, but only its covered side gets the penalty. */
    mk_set_tile(&w, 8u, 6u, MK_TILE_WALKABLE);
    mk_set_tile(&w, 8u, 7u, MK_TILE_LOW_COVER);
    mk_set_tile(&w, 8u, 8u, MK_TILE_WALKABLE);
    w.px[attacker] = 7.5f; w.py[attacker] = 7.5f;
    CHECK(mk_calc_shot_preview(&w, attacker, target, &pv), "low-cover shot must remain valid");
    CHECK(pv.cover_tier == 1 && pv.cover_dir == 1 && !pv.flanked,
          "western low cover must protect only from the west");
    w.px[attacker] = 9.5f; w.py[attacker] = 10.5f;
    CHECK(mk_calc_shot_preview(&w, attacker, target, &pv) && pv.cover_tier == 0 && pv.flanked == 1,
          "northern shot must flank western low cover");

    /* Real-time projectile damage uses the same direction, not an omnidirectional flag. */
    {
        uint32_t shot;
        w.cfg.mode = MK_MODE_REALTIME;
        w.px[attacker] = 7.5f; w.py[attacker] = 7.5f;
        w.hp[target] = 100.0f;
        shot = mk_spawn_entity(&w, 9.2f, 7.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 1.0f, 0.0f,
                               MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 0u);
        w.cold[shot].owner_id = attacker;
        w.cold[shot].damage = 10.0f;
        mk_step_fused_soa(&w, 0.0f);
        CHECK(fabsf(w.hp[target] - 92.5f) < 1e-4f,
              "western projectile must receive the low-cover damage reduction");

        w.px[attacker] = 9.5f; w.py[attacker] = 10.5f;
        w.hp[target] = 100.0f;
        shot = mk_spawn_entity(&w, 9.2f, 7.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 1.0f, 0.0f,
                               MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 0u);
        w.cold[shot].owner_id = attacker;
        w.cold[shot].damage = 10.0f;
        mk_step_fused_soa(&w, 0.0f);
        CHECK(fabsf(w.hp[target] - 90.0f) < 1e-4f,
              "northern projectile must flank and deal full damage");
    }

    free(mem);
    return 0;
}

static int test_determinism_and_soa_aos_parity(void) {
    MK_Config cfg = { 1024u, 64u, 64u, 32u, 32u, 2.0f, 1024u, MK_MODE_REALTIME };
    size_t req = mk_required_bytes(&cfg, 1);
    void *mem_a = malloc(req), *mem_b = malloc(req), *mem_a2 = malloc(req);
    MK_World wa, wb, wa2;
    uint32_t seed;
    uint64_t h1;

    CHECK(mem_a && mem_b && mem_a2, "alloc failed");
    CHECK(mk_world_init(&wa, &cfg, mem_a, req, 1), "wa init failed");
    CHECK(mk_world_init(&wb, &cfg, mem_b, req, 1), "wb init failed");
    CHECK(mk_world_init(&wa2, &cfg, mem_a2, req, 1), "wa2 init failed");
    build_test_map(&wa); build_test_map(&wb); build_test_map(&wa2);

    seed = 0x12345678u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        float x = 14.5f + (float)i * 2.0f;
        mk_spawn_entity(&wa,  x, 12.5f, 0.0f, 0.4f, 0.1f, 0.0f, 0.45f, 120.0f, 11.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
        mk_spawn_entity(&wb,  x, 12.5f, 0.0f, 0.4f, 0.1f, 0.0f, 0.45f, 120.0f, 11.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
        mk_spawn_entity(&wa2, x, 12.5f, 0.0f, 0.4f, 0.1f, 0.0f, 0.45f, 120.0f, 11.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    }
    for (uint32_t i = 0u; i < 200u; ++i) {
        float rx, ry, vx, vy;
        seed = seed * 1664525u + 1013904223u; rx = 4.0f + (float)((seed >> 8) % 56u);
        seed = seed * 1664525u + 1013904223u; ry = 4.0f + (float)((seed >> 8) % 56u);
        seed = seed * 1664525u + 1013904223u; vx = ((float)((seed >> 8) % 100u) / 50.0f - 1.0f) * 2.0f;
        seed = seed * 1664525u + 1013904223u; vy = ((float)((seed >> 8) % 100u) / 50.0f - 1.0f) * 2.0f;
        mk_spawn_entity(&wa,  rx, ry, 0.0f, vx, vy, 0.0f, 0.4f, 40.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
        mk_spawn_entity(&wb,  rx, ry, 0.0f, vx, vy, 0.0f, 0.4f, 40.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
        mk_spawn_entity(&wa2, rx, ry, 0.0f, vx, vy, 0.0f, 0.4f, 40.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    }
    mk_spawn_entity(&wa,  10.5f, 10.5f, 0.1f, 12.0f, 0.0f, 0.0f, 0.25f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    mk_spawn_entity(&wb,  10.5f, 10.5f, 0.1f, 12.0f, 0.0f, 0.0f, 0.25f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    mk_spawn_entity(&wa2, 10.5f, 10.5f, 0.1f, 12.0f, 0.0f, 0.0f, 0.25f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    mk_sync_soa_to_aos(&wb);

    for (int t = 0; t < 120; ++t) {
        mk_step_fused_soa(&wa, 1.0f / 60.0f);
        mk_step_fused_soa(&wa2, 1.0f / 60.0f);
        mk_step_baseline_aos(&wb, 1.0f / 60.0f);
    }
    h1 = mk_world_hash(&wa);
    CHECK(mk_world_hash(&wa2) == h1, "3D SoA monokernel must be bit-for-bit deterministic");
    CHECK(wa.stats.visible_tiles == wb.stats.visible_tiles, "SoA/AoS visible tile count mismatch");
    CHECK(wa.stats.los_rays_cast == wb.stats.los_rays_cast, "SoA/AoS LoS rays mismatch");
    for (uint32_t i = 0u; i < wa.entity_count; ++i) {
        float dp = fabsf(wa.px[i] - wb.aos_entities[i].px) + fabsf(wa.py[i] - wb.aos_entities[i].py)
                 + fabsf(wa.pz[i] - wb.aos_entities[i].pz);
        CHECK(dp < 1e-2f, "SoA/AoS 3D position diverged");
    }

    free(mem_a); free(mem_b); free(mem_a2);
    return 0;
}

static int test_astar_pathfinding(void) {
    MK_Config cfg = { 256u, 40u, 40u, 20u, 20u, 2.0f, 256u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    int32_t path[256];
    float cost = 0.0f, cost_rough = 0.0f;
    uint32_t steps;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "init failed");
    build_test_map(&w);

    /* Route around bunker wall at y=20 (openings at x=20..22) */
    steps = mk_find_path(&w, 15, 18, 15, 22, path, 128u, &cost);
    CHECK(steps > 4u && cost > 4.0f, "path around wall must detour through doorway");
    for (uint32_t i = 0u; i < steps; ++i) {
        uint8_t t = mk_get_tile(&w, path[i * 2u], path[i * 2u + 1u]);
        CHECK((t & MK_TILE_WALKABLE) && !(t & (MK_TILE_HIGH_COVER | MK_TILE_LOW_COVER)),
              "path step must land on walkable unblocked tile");
    }
    CHECK(path[(steps - 1u) * 2u] == 15 && path[(steps - 1u) * 2u + 1u] == 22,
          "path must terminate at exact goal");

    /* Difficult rubble at (24..26, 10) increases movement cost */
    steps = mk_find_path(&w, 25, 9, 25, 10, path, 128u, &cost_rough);
    CHECK(steps == 1u && fabsf(cost_rough - 2.0f) < 1e-4f, "difficult terrain step must cost 2.0 AP");

    /* High sheer sniper deck (z=2.8 > 1.5 step height) is unreachable on foot */
    steps = mk_find_path(&w, 24, 13, 26, 13, path, 128u, &cost);
    CHECK(steps == 0u, "sheer 2.8m cliff must block A* pathfinding");

    /* Corner-cutting diagonal check around wall end (x=9 open, x=10 wall at y=20) */
    steps = mk_find_path(&w, 9, 19, 10, 21, path, 128u, &cost);
    CHECK(steps >= 2u, "path around wall corner must succeed without cutting through wall");
    for (uint32_t i = 0u; i < steps; ++i) {
        CHECK(!(path[i * 2u] == 10 && path[i * 2u + 1u] == 20), "path must never enter wall tile");
    }

    free(mem);
    return 0;
}

static int run_tactical_sim(uint32_t seed, uint64_t *out_hash, uint32_t *out_winner, uint32_t *out_events) {
    MK_Config cfg = { 256u, 40u, 40u, 20u, 20u, 2.0f, 256u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    uint32_t sq_front, sq_flank, sq_sniper, enemy;
    MK_ShotPreview pv_cov, pv_flank, pv_high;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "init failed");
    build_test_map(&w);

    /* Enemy tucked behind low-cover barricade at y=16 (tile 16,17) */
    sq_front  = mk_spawn_entity(&w, 16.5f, 13.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 14.0f,
                                MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    sq_flank  = mk_spawn_entity(&w, 18.5f, 17.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 14.0f,
                                MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    sq_sniper = mk_spawn_entity(&w, 26.5f, 13.5f, 2.8f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 18.0f,
                                MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    enemy     = mk_spawn_entity(&w, 16.5f, 17.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 26.0f, 12.0f,
                                MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    w.cold[sq_sniper].weapon_range = 14.0f;
    w.cold[sq_front].weapon_range  = 10.0f;
    w.cold[sq_flank].weapon_range  = 10.0f;
    w.cold[enemy].weapon_range     = 10.0f;

    CHECK(mk_calc_shot_preview(&w, sq_front, enemy, &pv_cov), "frontal shot must be valid over low cover");
    CHECK(pv_cov.cover_tier == 1 && pv_cov.flanked == 0, "frontal shot must respect low cover");
    CHECK(mk_calc_shot_preview(&w, sq_flank, enemy, &pv_flank), "flank shot must be valid");
    CHECK(pv_flank.cover_tier == 0 && pv_flank.flanked == 1, "side shot must flank cover");
    CHECK(pv_flank.hit_chance > pv_cov.hit_chance + 0.15f, "flanking must significantly raise hit chance");
    CHECK(mk_calc_shot_preview(&w, sq_sniper, enemy, &pv_high), "sniper high-ground shot must be valid");
    CHECK(pv_high.high_ground == 1 && pv_high.expected_dmg > pv_cov.expected_dmg,
          "high ground must grant damage bonus");

    mk_tactical_start(&w, seed);
    CHECK(mk_tactical_active_unit(&w) == sq_front, "squad unit 0 must act first");
    CHECK(mk_tactical_move(&w, enemy, 17, 17) == 0, "out-of-turn move must be rejected");
    CHECK(mk_tactical_move(&w, sq_front, 16, 14) == 1, "valid 1-tile move must succeed");
    CHECK(w.cold[sq_front].ap < w.cold[sq_front].max_ap, "move must spend AP");

    /* Run deterministic rounds until squad wins or cap reached */
    for (int step = 0; step < 64 && w.tactical.winner_team == 0u; ++step) {
        uint32_t u = mk_tactical_active_unit(&w);
        if (u == UINT32_MAX) break;
        if (w.team[u] == MK_TEAM_ENEMY) {
            mk_tactical_step_enemy_ai(&w, u);
        } else {
            mk_tactical_attack(&w, u, enemy);
            mk_tactical_attack(&w, u, enemy);
        }
        mk_tactical_end_turn(&w);
    }
    CHECK(w.tactical.winner_team == MK_TEAM_SQUAD, "3-unit squad must defeat single enemy");
    *out_hash   = mk_world_hash(&w);
    *out_winner = w.tactical.winner_team;
    *out_events = w.event_count;
    free(mem);
    return 0;
}

static int test_tactical_combat_and_ai(void) {
    uint64_t h1 = 0u, h2 = 0u;
    uint32_t w1 = 0u, w2 = 0u, e1 = 0u, e2 = 0u;
    if (run_tactical_sim(0xC0FFEE42u, &h1, &w1, &e1) != 0) return 1;
    if (run_tactical_sim(0xC0FFEE42u, &h2, &w2, &e2) != 0) return 1;
    CHECK(h1 == h2 && w1 == w2 && e1 == e2 && e1 > 0u,
          "tactical turn combat + enemy AI must be bit-for-bit deterministic");
    return 0;
}

static int test_arena_snapshot_replay(void) {
    MK_Config cfg = { 64u, 40u, 40u, 20u, 20u, 2.0f, 64u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem1 = malloc(req), *mem2 = malloc(req);
    MK_World w1, w2;
    uint32_t s0, s1, e0, e1;
    int32_t path_xy[128];

    CHECK(mem1 && mem2 && mk_world_init(&w1, &cfg, mem1, req, 0) && mk_world_init(&w2, &cfg, mem2, req, 0),
          "snapshot init failed");
    build_test_map(&w1);
    s0 = mk_spawn_entity(&w1, 14.5f, 12.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 14.0f,
                         MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    s1 = mk_spawn_entity(&w1, 18.5f, 13.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 100.0f, 14.0f,
                         MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    e0 = mk_spawn_entity(&w1, 14.5f, 17.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 60.0f, 12.0f,
                         MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    e1 = mk_spawn_entity(&w1, 20.5f, 18.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 60.0f, 12.0f,
                         MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    w1.cold[s0].weapon_range = 12.0f; w1.cold[s0].damage = 22.0f;
    w1.cold[s1].weapon_range = 12.0f; w1.cold[s1].damage = 22.0f;
    w1.cold[e0].weapon_range = 10.0f; w1.cold[e0].damage = 14.0f;
    w1.cold[e1].weapon_range = 10.0f; w1.cold[e1].damage = 14.0f;
    mk_tactical_start(&w1, 0x5A17E1u);
    CHECK(mk_tactical_move(&w1, s0, 15, 13) == 1, "snapshot pre-move must succeed");
    mk_tactical_end_turn(&w1);

    /* Snapshot aligned arena payload (starts at w.px, invariant to malloc mod-64 padding) + metadata */
    {
        size_t pad1 = (size_t)((const uint8_t *)(const void *)w1.px - (const uint8_t *)w1.arena_base);
        size_t payload = w1.arena_used - pad1;
        memcpy(w2.px, w1.px, payload);
    }
    w2.entity_count   = w1.entity_count;
    w2.instance_count = w1.instance_count;
    w2.event_count    = w1.event_count;
    w2.pf_gen         = w1.pf_gen;
    w2.stats          = w1.stats;
    w2.tactical       = w1.tactical;
    w2.cam            = w1.cam;
    w2.static_light_count = w1.static_light_count;
    w2.light_count        = w1.light_count;
    memcpy(w2.lights, w1.lights, sizeof(w1.lights));
    CHECK(mk_world_hash(&w1) == mk_world_hash(&w2), "restored snapshot hash must match immediately");

    /* Run an extra path query on w1 only; cold A* scratch must not break replay parity */
    (void)mk_find_path(&w1, 15, 13, 20, 18, path_xy, 64u, NULL);

    for (int step = 0; step < 20 && w1.tactical.winner_team == 0u; ++step) {
        uint32_t u1 = mk_tactical_active_unit(&w1);
        uint32_t u2 = mk_tactical_active_unit(&w2);
        CHECK(u1 == u2, "snapshot replay active unit diverged");
        if (u1 == UINT32_MAX) break;
        if (w1.team[u1] == MK_TEAM_ENEMY) {
            mk_tactical_step_enemy_ai(&w1, u1);
            mk_tactical_step_enemy_ai(&w2, u2);
        } else {
            uint32_t tgt = (w1.flags[e0] & MK_ENT_ALIVE) ? e0 : e1;
            mk_tactical_attack(&w1, u1, tgt);
            mk_tactical_attack(&w2, u2, tgt);
        }
        mk_tactical_end_turn(&w1);
        mk_tactical_end_turn(&w2);
        CHECK(mk_world_hash(&w1) == mk_world_hash(&w2), "snapshot replay world hash diverged");
        CHECK(w1.tactical.rng_state == w2.tactical.rng_state, "snapshot replay RNG diverged");
    }
    CHECK(w1.event_count == w2.event_count && w1.tactical.round_index == w2.tactical.round_index,
          "snapshot replay event/round counters diverged");
    free(mem1);
    free(mem2);
    return 0;
}

static int test_projectile_ownership_and_reveal(void) {
    MK_Config cfg = { 64u, 32u, 32u, 16u, 16u, 2.0f, 64u, MK_MODE_REALTIME };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    uint32_t p1, p2, enemy, proj_sq, proj_legacy;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "ownership init failed");

    p1 = mk_spawn_entity(&w, 10.5f, 10.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.45f, 100.0f, 8.0f,
                         MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    p2 = mk_spawn_entity(&w, 11.2f, 10.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.45f, 100.0f, 8.0f,
                         MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    enemy = mk_spawn_entity(&w, 12.1f, 10.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.45f, 100.0f, 0.0f,
                            MK_TEAM_ENEMY, 0u, MK_MESH_ALIEN_BUG, 1u);

    proj_sq = mk_spawn_entity(&w, 10.5f, 10.5f, 0.1f, 60.0f, 0.0f, 0.0f, 0.3f, 1.0f, 0.0f,
                              MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    w.cold[proj_sq].owner_id = p1;
    w.cold[proj_sq].damage   = 25.0f;

    for (int t = 0; t < 5; ++t) mk_step_fused_soa(&w, 1.0f / 60.0f);
    CHECK(fabsf(w.hp[p1] - 100.0f) < 1e-4f, "owned projectile must never hit shooter");
    CHECK(fabsf(w.hp[p2] - 100.0f) < 1e-4f, "owned projectile must skip same-team ally");
    CHECK(w.hp[enemy] < 100.0f, "owned projectile must hit opposing team");

    /* Legacy owner_id == UINT32_MAX still hits any non-projectile entity */
    proj_legacy = mk_spawn_entity(&w, 10.5f, 10.5f, 0.1f, 0.0f, 0.0f, 0.0f, 0.3f, 1.0f, 0.0f,
                                  MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    w.cold[proj_legacy].damage = 10.0f;
    mk_step_fused_soa(&w, 1.0f / 60.0f);
    CHECK(w.hp[p1] < 100.0f, "legacy unowned projectile must preserve hit-all behavior");

    /* mk_reveal_circle sets visible & explored bits within radius only */
    memset(w.visible_bits, 0, (size_t)w.bitset_words * sizeof(uint64_t));
    memset(w.explored_bits, 0, (size_t)w.bitset_words * sizeof(uint64_t));
    mk_reveal_circle(&w, 25.5f, 25.5f, 2.5f);
    CHECK(mk_bitset_test(w.visible_bits, 25u * 32u + 25u) == 1, "center tile must be visible");
    CHECK(mk_bitset_test(w.explored_bits, 25u * 32u + 27u) == 1, "in-radius tile must be explored");
    CHECK(mk_bitset_test(w.visible_bits, 20u * 32u + 20u) == 0, "far tile must stay hidden");

    free(mem);
    return 0;
}

static int test_biomechanical_animation(void) {
    MK_Config cfg = { 64u, 32u, 32u, 16u, 16u, 2.0f, 64u, MK_MODE_REALTIME };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    uint32_t u;
    float dt = 1.0f / 60.0f;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "bio anim init failed");
    for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) mk_set_tile(&w, x, y, MK_TILE_WALKABLE);
    }

    /* 1. Verify exact anatomical leg reach across all 16 stride buckets (L1=L2=0.32m) */
    for (uint8_t q = 0u; q < 16u; ++q) {
        float Lc = mk_anim_stride_cycle(q);
        float duty = mk_anim_stance_duty(q);
        float half_s = 0.5f * duty * Lc;
        CHECK(half_s > 0.18f && half_s < 0.285f, "half-stride must stay strictly within anatomical IK leg reach");
    }

    /* 2. Lossless packing of all 16 clips & stride buckets */
    for (uint8_t c = 0u; c < 16u; ++c) {
        uint32_t p = mk_pack_anim2(0.75f, -1.2f, c, (uint8_t)(15u - c), 0.5f);
        CHECK(((p >> 16) & 15u) == (uint32_t)c, "clip id round-trip mismatch");
        CHECK(((p >> 20) & 15u) == (uint32_t)(15u - c), "stride_q round-trip mismatch");
    }

    u = mk_spawn_entity(&w, 6.0f, 16.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.35f, 100.0f, 10.0f,
                        MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    mk_anim_set_scale(&w, u, 1.15f);
    mk_anim_snap_pose(&w, u);

    /* 3. Exact 0.000m zero-slip foot stance during steady walk, jog, and sprint */
    {
        const float speeds[3] = { 2.4f, 4.8f, 7.4f };
        const uint8_t want_clips[3] = { MK_ANIM_WALK, MK_ANIM_JOG, MK_ANIM_SPRINT };
        for (int s = 0; s < 3; ++s) {
            w.px[u] = 4.0f; w.py[u] = 16.0f;
            w.vx[u] = speeds[s]; w.vy[u] = 0.0f; w.yaw[u] = 0.0f;
            mk_anim_snap_pose(&w, u);
            for (int t = 0; t < 24; ++t) mk_step_fused_soa(&w, dt);
            CHECK(w.anim[u].active_clip == want_clips[s], "speed must select expected walk/jog/sprint clip");
            {
                float Lc = mk_anim_stride_cycle(w.anim[u].stride_q) * w.anim[u].scale;
                float duty = mk_anim_stance_duty(w.anim[u].stride_q);
                uint8_t sq0 = w.anim[u].stride_q;
                float u0 = w.anim[u].gait_phase;
                float foot_x0, foot_x1;
                /* Advance until left foot enters stance [0.05 .. duty*0.5] */
                int guard = 0;
                while ((u0 < 0.05f || u0 > duty * 0.55f) && guard++ < 120) {
                    mk_step_fused_soa(&w, dt);
                    u0 = w.anim[u].gait_phase;
                }
                sq0 = w.anim[u].stride_q;
                Lc = mk_anim_stride_cycle(sq0) * w.anim[u].scale;
                duty = mk_anim_stance_duty(sq0);
                foot_x0 = w.px[u] + (0.5f - u0 / duty) * duty * Lc;
                mk_step_fused_soa(&w, dt);
                CHECK(w.anim[u].stride_q == sq0, "steady speed must keep constant stride_q");
                foot_x1 = w.px[u] + (0.5f - w.anim[u].gait_phase / duty) * duty * Lc;
                CHECK(fabsf(foot_x1 - foot_x0) < 1e-4f, "planted world foot must have 0.000m slip during stance");
            }
        }
    }

    /* 4. Independent upper-body aim vs lower-body 360-deg Strafe & Backpedal */
    w.px[u] = 16.0f; w.py[u] = 16.0f; w.yaw[u] = 0.0f;
    w.vx[u] = 0.0f; w.vy[u] = 4.2f; /* Moving North while aiming East */
    mk_anim_snap_pose(&w, u);
    for (int t = 0; t < 25; ++t) {
        mk_anim_set_aim(&w, u, 0.0f);
        mk_step_fused_soa(&w, dt);
    }
    CHECK(w.anim[u].active_clip == MK_ANIM_STRAFE, "lateral move vs aim must select MK_ANIM_STRAFE");
    CHECK(fabsf(w.anim[u].torso_twist) > 0.20f, "strafe must twist torso toward aim direction");

    w.px[u] = 16.0f; w.py[u] = 16.0f;
    w.vx[u] = -3.2f; w.vy[u] = 0.0f; /* Moving West while aiming East */
    mk_anim_snap_pose(&w, u);
    for (int t = 0; t < 25; ++t) {
        mk_anim_set_aim(&w, u, 0.0f);
        mk_step_fused_soa(&w, dt);
    }
    CHECK(w.anim[u].active_clip == MK_ANIM_BACKPEDAL, "rearward move vs aim must select MK_ANIM_BACKPEDAL");
    CHECK(fabsf(w.anim[u].legs_yaw) < 0.25f, "backpedal legs must keep facing threat so knees bend forward");

    /* 5. Standing idle deadzone (+/-41 deg) vs boot step-pivot beyond 41 deg */
    w.vx[u] = 0.0f; w.vy[u] = 0.0f; w.yaw[u] = 0.0f;
    mk_anim_snap_pose(&w, u);
    mk_anim_set_stance(&w, u, MK_STANCE_AIM);
    for (int t = 0; t < 15; ++t) {
        mk_anim_set_aim(&w, u, 0.50f); /* 28.6 deg: inside deadzone */
        mk_step_fused_soa(&w, dt);
    }
    CHECK(fabsf(w.anim[u].legs_yaw) < 0.01f, "legs must stay planted inside +/-41 deg aim deadzone");
    CHECK(fabsf(w.anim[u].torso_twist - 0.50f) < 0.02f, "torso must track aim inside deadzone");
    CHECK(w.anim[u].active_clip == MK_ANIM_AIM, "standing aim stance must select MK_ANIM_AIM");
    for (int t = 0; t < 20; ++t) {
        mk_anim_set_aim(&w, u, 2.00f); /* 115 deg: exceeds deadzone -> boot pivot! */
        mk_step_fused_soa(&w, dt);
    }
    CHECK(w.anim[u].legs_yaw > 0.55f, "boots must step-pivot when aim exceeds +/-41 deg deadzone");

    /* 6. Tactical crouch, explicit action triggers, and automatic hit flinch */
    mk_anim_set_stance(&w, u, MK_STANCE_CROUCH);
    for (int t = 0; t < 20; ++t) mk_step_fused_soa(&w, dt);
    CHECK(w.anim[u].active_clip == MK_ANIM_CROUCH && w.anim[u].crouch_w > 0.7f, "crouch stance must blend smoothly");

    mk_anim_trigger(&w, u, MK_ANIM_THROW, 0.45f);
    mk_step_fused_soa(&w, dt);
    CHECK(w.anim[u].active_clip == MK_ANIM_THROW, "triggered throw clip must activate immediately");

    /* Wait for throw to finish, then drop HP to verify automatic flinch */
    for (int t = 0; t < 35; ++t) mk_step_fused_soa(&w, dt);
    w.hp[u] -= 12.0f;
    mk_step_fused_soa(&w, dt);
    CHECK(w.anim[u].active_clip == MK_ANIM_FLINCH, "taking HP damage must auto-trigger MK_ANIM_FLINCH");

    free(mem);
    return 0;
}

static int test_standalone_animation_state(void) {
    MK_AnimState a;
    MK_Instance inst;
    const float dt = 1.0f / 60.0f;
    const float step = 4.2f * dt;
    float px = 4.0f, py = 8.0f;
    float phase0, expected;

    memset(&a, 0, sizeof(a));
    memset(&inst, 0, sizeof(inst));
    mk_anim_state_init(&a, px, py, 100.0f, 0.0f, 7u);
    mk_anim_state_set_scale(&a, 1.25f);
    mk_anim_state_set_stance(&a, MK_STANCE_COMBAT);
    for (int i = 0; i < 30; ++i) {
        px += step;
        mk_anim_state_set_aim(&a, MK_PI_F * 0.5f); /* Travel east while aiming north. */
        mk_anim_state_update(&a, MK_MESH_RANGER, MK_TEAM_SQUAD,
                             MK_ENT_ACTIVE | MK_ENT_ALIVE, px, py, 100.0f, 0.0f, dt);
    }
    CHECK(a.initialized >= 2u, "standalone overlay rig must initialize");
    CHECK(a.active_clip == MK_ANIM_STRAFE, "standalone rig must share strafe selection");
    CHECK(fabsf(a.torso_twist) > 0.20f, "standalone rig must twist torso toward aim");

    phase0 = a.gait_phase;
    px += step;
    mk_anim_state_set_aim(&a, MK_PI_F * 0.5f);
    mk_anim_state_update(&a, MK_MESH_RANGER, MK_TEAM_SQUAD,
                         MK_ENT_ACTIVE | MK_ENT_ALIVE, px, py, 100.0f, 0.0f, dt);
    expected = fmodf(phase0 + step / (mk_anim_stride_cycle(a.stride_q) * a.scale), 1.0f);
    CHECK(fabsf(a.gait_phase - expected) < 1e-5f,
          "standalone gait phase must be distance-locked at the rendered scale");

    mk_anim_state_write_instance(&a, &inst);
    CHECK(inst.height_q8 == a.packed_h && inst.entity_id == a.packed_ext,
          "standalone rig must pack both legacy and extended overlay pose channels");

    mk_anim_state_trigger(&a, MK_ANIM_THROW, 0.45f);
    mk_anim_state_update(&a, MK_MESH_RANGER, MK_TEAM_SQUAD,
                         MK_ENT_ACTIVE | MK_ENT_ALIVE, px, py, 100.0f, 0.0f, dt);
    CHECK(a.active_clip == MK_ANIM_THROW, "standalone rig must support action clips");

    mk_anim_state_set_stance(&a, MK_STANCE_CROUCH);
    a.crouch_w = 0.8f;
    mk_anim_state_snap(&a, 20.0f, 21.0f, 88.0f, 1.0f);
    CHECK(a.action_clip == 0u && a.action_t == 0.0f && a.action_dur == 0.0f,
          "pose snap must clear one-shot actions");
    CHECK(a.crouch_w == 0.0f && a.move_speed == 0.0f && a.gait_phase == 0.0f,
          "pose snap must clear crouch, speed, and stride transients");
    CHECK(a.scale == 1.25f && a.stance == MK_STANCE_CROUCH,
          "pose snap must preserve intentional scale and stance");
    CHECK(a.prev_px == 20.0f && a.prev_py == 21.0f && a.prev_hp == 88.0f && a.initialized == 2u,
          "pose snap must reset history at the new position");
    return 0;
}

static int test_crouch_combat_dive_and_vault(void) {
    MK_Config cfg = { 16u, 16u, 16u, 8u, 8u, 2.0f, 32u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    uint32_t u;
    int32_t path[64];
    float cost = 0.0f;
    uint32_t steps;
    CHECK(mem != NULL, "alloc failed");
    CHECK(mk_world_init(&w, &cfg, mem, req, 0) != 0, "world init failed");

    /* 1. Deep cover crouch when in MK_STANCE_COMBAT behind low cover */
    u = mk_spawn_entity(&w, 4.5f, 4.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.35f, 100.0f, 20.0f,
                        MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_IN_COVER, MK_MESH_RANGER, 0u);
    mk_anim_set_stance(&w, u, MK_STANCE_COMBAT);
    for (int i = 0; i < 20; ++i) mk_anim_update_all(&w, 0.05f);
    CHECK(w.anim[u].active_clip == MK_ANIM_CROUCH && w.anim[u].crouch_w > 0.85f,
          "combat unit behind low cover must hunker into deep cover crouch");

    /* 2. Crouched combat movement while minding enemies (aim perpendicular to travel) */
    w.flags[u] &= (uint8_t)~MK_ENT_IN_COVER;
    for (int i = 0; i < 16; ++i) {
        w.px[u] += 0.14f; /* Move east at 2.8 m/s while aiming north */
        mk_anim_set_aim(&w, u, MK_PI_F * 0.5f);
        mk_anim_update_all(&w, 0.05f);
    }
    CHECK(w.anim[u].active_clip == MK_ANIM_STRAFE && w.anim[u].crouch_w > 0.60f,
          "moving in combat stance must stay crouched while tracking enemy aim");
    CHECK(((w.anim[u].packed_h >> 14) & 3u) == 1u,
          "crouched combat movement must pack crouch bit (act=1) into height_q8");

    /* 3. Acrobatic clip packing: Ukemi dive (act=3), Dive-to-cover (act=1), Vault (act=2) */
    mk_anim_trigger(&w, u, MK_ANIM_DASH, 0.45f);
    mk_anim_update_all(&w, 0.05f);
    CHECK(w.anim[u].active_clip == MK_ANIM_DASH && ((w.anim[u].packed_h >> 14) & 3u) == 3u &&
          ((w.anim[u].packed_ext >> 16) & 15u) == MK_ANIM_DASH,
          "MK_ANIM_DASH must pack as full headfirst dive + ukemi roll (wire clip=15, act=3)");

    w.flags[u] |= MK_ENT_IN_COVER;
    mk_anim_trigger(&w, u, MK_ANIM_DIVE_COVER, 0.40f);
    mk_anim_update_all(&w, 0.05f);
    CHECK(w.anim[u].active_clip == MK_ANIM_DIVE_COVER && ((w.anim[u].packed_h >> 14) & 3u) == 1u &&
          ((w.anim[u].packed_ext >> 16) & 15u) == MK_ANIM_DASH,
          "MK_ANIM_DIVE_COVER must pack as dive-into-cover (wire clip=15, act=1)");
    for (int i = 0; i < 10; ++i) mk_anim_update_all(&w, 0.05f);
    CHECK(w.anim[u].active_clip == MK_ANIM_CROUCH && w.anim[u].crouch_w >= 0.90f,
          "finishing MK_ANIM_DIVE_COVER must land seamlessly in deep cover crouch");

    mk_anim_trigger(&w, u, MK_ANIM_VAULT, 0.42f);
    mk_anim_update_all(&w, 0.05f);
    CHECK(w.anim[u].active_clip == MK_ANIM_VAULT && ((w.anim[u].packed_h >> 14) & 3u) == 2u &&
          ((w.anim[u].packed_ext >> 16) & 15u) == MK_ANIM_DASH,
          "MK_ANIM_VAULT must pack as low-cover vault (wire clip=15, act=2)");

    /* 4. Vault-over-low-cover pathfinding vs non-vaultable prison bars & full walls */
    for (uint32_t y = 0u; y < 16u; ++y) {
        mk_set_tile(&w, 8u, y, MK_TILE_HIGH_COVER);
    }
    /* Non-vaultable low cover (e.g. locked cell bars) MUST block pathfinding */
    mk_set_tile(&w, 8u, 6u, MK_TILE_LOW_COVER);
    CHECK(mk_can_vault_between(&w, 7, 6, 9, 6) == 0, "non-vaultable low cover must not be vaultable");
    steps = mk_find_path(&w, 6, 6, 10, 6, path, 32u, &cost);
    CHECK(steps == 0u, "path must stay blocked by non-vaultable cell bars");

    /* Vaultable waist-high cover (sandbags/pallets/crates) permits a 2-tile cardinal vault! */
    mk_set_tile(&w, 8u, 6u, (uint8_t)(MK_TILE_LOW_COVER | MK_TILE_VAULTABLE));
    CHECK(mk_can_vault_between(&w, 7, 6, 9, 6) == 1, "MK_TILE_VAULTABLE low cover must allow cardinal vault");
    CHECK(mk_can_vault_between(&w, 7, 5, 9, 5) == 0, "high cover wall must never be vaultable");
    steps = mk_find_path(&w, 6, 6, 10, 6, path, 32u, &cost);
    CHECK(steps == 3u && path[0] == 7 && path[1] == 6 && path[2] == 9 && path[3] == 6 &&
          path[4] == 10 && path[5] == 6,
          "mk_find_path must step to cover edge, vault 2 tiles directly over it, and continue");
    CHECK(cost > 4.0f && cost < 4.3f, "vault path cost must be 1.0 + 2.15 + 1.0 = 4.15");

    free(mem);
    return 0;
}

static int test_organic_life_and_momentum(void) {
    MK_AnimState a, b;
    const float dt = 1.0f / 60.0f;
    float px = 4.0f, py = 4.0f, ang = 0.0f;
    uint8_t bank_byte;

    /* 1. Distinct actor seeds survive mk_anim_state_snap() so squads never breathe in lockstep */
    mk_anim_state_init(&a, 2.0f, 2.0f, 100.0f, 0.0f, 11u);
    mk_anim_state_init(&b, 3.0f, 2.0f, 100.0f, 0.0f, 29u);
    mk_anim_state_snap(&a, 2.0f, 2.0f, 100.0f, 0.0f);
    mk_anim_state_snap(&b, 3.0f, 2.0f, 100.0f, 0.0f);
    CHECK(a.seed == 11u && b.seed == 29u, "mk_anim_state_snap must preserve per-actor seed");
    CHECK(fabsf(a.idle_phase - b.idle_phase) > 0.01f && fabsf(a.macro_phase - b.macro_phase) > 0.01f,
          "distinct actors must have desynchronized breathing and macro idle phases");

    /* 2. Calm head-look damps smoothly instead of snapping 90 deg in a single 16 ms frame */
    mk_anim_state_set_stance(&a, MK_STANCE_CALM);
    mk_anim_state_set_aim(&a, 0.70f);
    mk_anim_state_update(&a, MK_MESH_CIVILIAN, MK_TEAM_SQUAD, MK_ENT_ACTIVE | MK_ENT_ALIVE,
                         2.0f, 2.0f, 100.0f, 0.0f, dt);
    CHECK(a.torso_twist > 0.03f && a.torso_twist < 0.35f,
          "calm head-look must turn smoothly over multiple frames instead of snapping instantaneously");
    for (int i = 0; i < 40; ++i) {
        mk_anim_state_set_aim(&a, 0.70f);
        mk_anim_state_update(&a, MK_MESH_CIVILIAN, MK_TEAM_SQUAD, MK_ENT_ACTIVE | MK_ENT_ALIVE,
                             2.0f, 2.0f, 100.0f, 0.0f, dt);
    }
    CHECK(fabsf(a.torso_twist - 0.70f) < 0.05f, "calm head-look must converge cleanly onto POI angle");

    /* 3. Carving a left turn while jogging produces positive centripetal turn banking in byte 3 */
    mk_anim_state_init(&a, px, py, 100.0f, 0.0f, 5u);
    mk_anim_state_snap(&a, px, py, 100.0f, 0.0f);
    mk_anim_state_set_stance(&a, MK_STANCE_CALM);
    for (int i = 0; i < 24; ++i) {
        ang += 0.055f; /* Turning left while running */
        px += cosf(ang) * 4.5f * dt;
        py += sinf(ang) * 4.5f * dt;
        mk_anim_state_update(&a, MK_MESH_RANGER, MK_TEAM_SQUAD, MK_ENT_ACTIVE | MK_ENT_ALIVE,
                             px, py, 100.0f, ang, dt);
    }
    bank_byte = (uint8_t)((a.packed_ext >> 24) & 255u);
    CHECK(a.turn_bank > 0.20f && bank_byte > 145u,
          "turning while jogging must pack centripetal turn-in banking into extended pose");

    return 0;
}

static int test_stairs_and_climbing(void) {
    MK_Config cfg = { 32u, 24u, 24u, 12u, 12u, 2.0f, 32u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    uint32_t u;
    const float dt = 1.0f / 60.0f;

    CHECK(mem && mk_world_init(&w, &cfg, mem, req, 0), "stair test init failed");
    for (uint32_t y = 0u; y < 24u; ++y) {
        for (uint32_t x = 0u; x < 24u; ++x) {
            mk_set_tile(&w, x, y, MK_TILE_WALKABLE);
            mk_set_tile_height(&w, x, y, 0.0f);
        }
    }
    /* Raised walkable deck at x=10..14, y=8..14 (height 0.36m -> 3-step stair edge) */
    for (uint32_t y = 8u; y <= 14u; ++y) {
        for (uint32_t x = 10u; x <= 14u; ++x) {
            mk_set_tile_height(&w, x, y, 0.36f);
        }
    }
    /* Sunken water basin at x=4..6, y=8..12 (must NOT form stairs!) */
    for (uint32_t y = 8u; y <= 12u; ++y) {
        for (uint32_t x = 4u; x <= 6u; ++x) {
            mk_set_tile_height(&w, x, y, -0.22f);
        }
    }
    /* Sheer 1.5m cliff at x=18, y=10 (must NOT form stairs!) */
    mk_set_tile_height(&w, 18u, 10u, 1.50f);

    CHECK(mk_is_stair_edge(&w, 10, 10, 9, 10) == 1, "walkable 0.36m step must register as stair edge");
    CHECK(mk_is_stair_edge(&w, 7, 10, 6, 10) == 0, "sunken water basin must not register as stair edge");
    CHECK(mk_is_stair_edge(&w, 18, 10, 17, 10) == 0, "sheer 1.5m cliff must not register as stair edge");

    /* Tile center stays flat; ramp glides continuously from x=9.56 to x=10.00; upper tile stays flat */
    CHECK(fabsf(mk_sample_ground_z(&w, 9.50f, 10.5f) - 0.0f) < 1e-5f, "lower tile center must stay flat");
    CHECK(fabsf(mk_sample_ground_z(&w, 9.78f, 10.5f) - 0.18f) < 0.01f, "stair midpoint must be half elevation");
    CHECK(fabsf(mk_sample_ground_z(&w, 9.99f, 10.5f) - 0.352f) < 0.015f, "stair top must meet upper landing");
    CHECK(fabsf(mk_sample_ground_z(&w, 10.50f, 10.5f) - 0.36f) < 1e-5f, "upper landing must stay flat");

    /* Walking uphill across stair edge activates climb_slope > 0 and packs act=3 with byte3 > 145 */
    u = mk_spawn_entity(&w, 8.8f, 10.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.35f, 100.0f, 10.0f,
                        MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
    mk_anim_set_stance(&w, u, MK_STANCE_CALM);
    mk_anim_snap_pose(&w, u);
    {
        float peak_up = 0.0f;
        uint8_t peak_act = 0u, peak_b3 = 0u;
        for (int i = 0; i < 24; ++i) {
            w.px[u] += 4.2f * dt;
            w.pz[u] = mk_sample_ground_z(&w, w.px[u], w.py[u]);
            mk_anim_update_all(&w, dt);
            if (w.anim[u].climb_slope > peak_up) {
                peak_up  = w.anim[u].climb_slope;
                peak_act = (uint8_t)((w.anim[u].packed_h >> 14) & 3u);
                peak_b3  = (uint8_t)((w.anim[u].packed_ext >> 24) & 255u);
            }
        }
        CHECK(peak_up > 0.35f && peak_act == 3u && peak_b3 > 165u,
              "ascending stairs must pack stair mode (act=3) with positive climb slope");
    }

    /* Walking downhill across stair edge activates climb_slope < 0 and packs act=3 with byte3 < 100 */
    w.px[u] = 10.6f; w.py[u] = 10.5f; w.pz[u] = 0.36f; w.yaw[u] = MK_PI_F;
    mk_anim_snap_pose(&w, u);
    {
        float peak_dn = 0.0f;
        uint8_t dn_act = 0u, dn_b3 = 255u;
        for (int i = 0; i < 24; ++i) {
            w.px[u] -= 4.2f * dt;
            w.pz[u] = mk_sample_ground_z(&w, w.px[u], w.py[u]);
            mk_anim_update_all(&w, dt);
            if (w.anim[u].climb_slope < peak_dn) {
                peak_dn = w.anim[u].climb_slope;
                dn_act  = (uint8_t)((w.anim[u].packed_h >> 14) & 3u);
                dn_b3   = (uint8_t)((w.anim[u].packed_ext >> 24) & 255u);
            }
        }
        CHECK(peak_dn < -0.35f && dn_act == 3u && dn_b3 < 95u,
              "descending stairs must pack stair mode (act=3) with negative climb slope");
    }

    free(mem);
    return 0;
}

static int test_unified_pause_menu(void) {
    MkPauseMenu m;
    MkPauseLayout L;
    int act = -1;
    const uint32_t dmask = (1u << 1) | (1u << 2) | (1u << 3);

    mk_pause_open(&m);
    CHECK(m.cursor == 0 && m.confirm_idx == -1 && m.entry_guard > 0.30f, "open sets entry guard");

    /* Phantom inputs right after entering pause must be absorbed */
    CHECK(mk_pause_step(&m, 0.05f, 4, dmask, 0, 1, 1, 0, 0, &act) == MK_PAUSE_BLOCKED, "entry guard blocks phantom down+confirm");
    CHECK(m.cursor == 0 && act == -1, "cursor untouched during entry guard");

    /* Let 0.35s entry guard expire */
    for (int i = 0; i < 10; ++i) (void)mk_pause_step(&m, 0.04f, 4, dmask, 0, 0, 0, 0, 0, &act);
    CHECK(m.entry_guard == 0.0f, "entry guard elapsed");

    /* Move down to Restart (destructive item 1) */
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 1, 0, 0, 0, &act) == MK_PAUSE_MOVED, "down moves cursor");
    CHECK(m.cursor == 1, "cursor at item 1");

    /* First confirm arms item 1 (does NOT trigger immediately!) */
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 1, 0, 0, &act) == MK_PAUSE_ARMED, "1st press arms restart");
    CHECK(mk_pause_is_armed(&m, 1) && act == -1, "item 1 armed without firing");

    /* Phantom double-press within 0.30s bounce guard is absorbed */
    CHECK(mk_pause_step(&m, 0.05f, 4, dmask, 0, 0, 1, 0, 0, &act) == MK_PAUSE_BLOCKED, "bounce press blocked");
    CHECK(mk_pause_is_armed(&m, 1) && act == -1, "still armed after blocked bounce");

    /* Pressing B cancels armed confirmation instead of resuming or restarting */
    CHECK(mk_pause_step(&m, 0.05f, 4, dmask, 0, 0, 0, 1, 0, &act) == MK_PAUSE_DISARMED, "B disarms safely");
    CHECK(m.confirm_idx == -1, "disarmed cleanly");

    /* Re-arm, wait >0.30s, then deliberate 2nd confirm executes item 1 */
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 1, 0, 0, &act) == MK_PAUSE_ARMED, "re-arm item 1");
    for (int i = 0; i < 10; ++i) (void)mk_pause_step(&m, 0.04f, 4, dmask, 0, 0, 0, 0, 0, &act);
    CHECK(mk_pause_confirm_ready(&m), "confirm ready after bounce guard");
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 1, 0, 0, &act) == MK_PAUSE_TRIGGER, "2nd deliberate press triggers");
    CHECK(act == 1 && m.confirm_idx == -1, "triggered exact action 1");

    /* Phone tap test: safe RESUME (0) triggers immediately; destructive (2) needs 2 deliberate taps */
    L = mk_pause_compute_layout(1920, 1080, 4, 0);
    CHECK(mk_pause_hit_button(&L, L.btn_x + L.btn_w * 0.5f, L.btn_y0 + 10.0f) == 0, "hit button 0");
    CHECK(mk_pause_hit_button(&L, L.btn_x + L.btn_w * 0.5f, L.btn_y0 + 2.0f * L.btn_step + 10.0f) == 2, "hit button 2");
    CHECK(mk_pause_hit_button(&L, 10.0f, 10.0f) == -1, "outside hit returns -1");

    mk_pause_queue_tap(&m, 2);
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 0, 0, 0, &act) == MK_PAUSE_ARMED, "1st tap arms item 2");
    mk_pause_queue_tap(&m, 2);
    CHECK(mk_pause_step(&m, 0.05f, 4, dmask, 0, 0, 0, 0, 0, &act) == MK_PAUSE_BLOCKED, "rapid double-tap blocked");
    for (int i = 0; i < 10; ++i) (void)mk_pause_step(&m, 0.04f, 4, dmask, 0, 0, 0, 0, 0, &act);
    mk_pause_queue_tap(&m, 2);
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 0, 0, 0, &act) == MK_PAUSE_TRIGGER && act == 2, "2nd deliberate tap triggers item 2");

    mk_pause_queue_tap(&m, 0);
    CHECK(mk_pause_step(&m, 0.016f, 4, dmask, 0, 0, 0, 0, 0, &act) == MK_PAUSE_TRIGGER && act == 0, "safe RESUME triggers immediately");
    return 0;
}

int main(void) {
    if (test_struct_packing_and_arena() != 0) return 1;
    if (test_3d_camera_orbit_frustum_and_pick() != 0) return 1;
    if (test_cover_elevation_los_and_fow() != 0) return 1;
    if (test_directional_cover_and_lean() != 0) return 1;
    if (test_determinism_and_soa_aos_parity() != 0) return 1;
    if (test_astar_pathfinding() != 0) return 1;
    if (test_tactical_combat_and_ai() != 0) return 1;
    if (test_arena_snapshot_replay() != 0) return 1;
    if (test_projectile_ownership_and_reveal() != 0) return 1;
    if (test_biomechanical_animation() != 0) return 1;
    if (test_standalone_animation_state() != 0) return 1;
    if (test_crouch_combat_dive_and_vault() != 0) return 1;
    if (test_organic_life_and_momentum() != 0) return 1;
    if (test_stairs_and_climbing() != 0) return 1;
    if (test_unified_pause_menu() != 0) return 1;
    printf("ALL 3D TESTS PASSED (32B packing, alignment, orbit/frustum/pick, elevation LoS/FoW, determinism, SoA==AoS, A*, tactical combat/AI, snapshot replay, projectile ownership/reveal, biomechanical zero-slip animation, standalone overlay rig, cover crouch, ukemi dive & vault, organic life & momentum, stairs & climbing, unified anti-phantom pause menu)\n");
    return 0;
}
