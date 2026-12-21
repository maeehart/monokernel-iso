#define _POSIX_C_SOURCE 199309L

#include "monokernel.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void populate_world(MK_World *w, uint32_t total_entities) {
    uint32_t seed = 0xCAFEBABEu;
    for (uint32_t y = 16u; y < w->cfg.map_h - 16u; y += 16u) {
        for (uint32_t x = 12u; x < w->cfg.map_w - 12u; ++x) {
            if ((x % 14u) < 3u) continue;
            mk_set_tile(w, x, y, ((x + y) & 1u) ? MK_TILE_HIGH_COVER : MK_TILE_LOW_COVER);
        }
    }
    mk_clear_dirty_atlas_bits(w);

    for (uint32_t i = 0u; i < 4u; ++i) {
        mk_spawn_entity(w, 60.0f + (float)i * 2.5f, 60.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.45f, 200.0f, 14.0f,
                        MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    }

    for (uint32_t i = 4u; i < total_entities; ++i) {
        float px, py, vx, vy;
        uint8_t team;
        seed = seed * 1664525u + 1013904223u; px = 2.0f + (float)((seed >> 8) % (w->cfg.map_w - 4u));
        seed = seed * 1664525u + 1013904223u; py = 2.0f + (float)((seed >> 8) % (w->cfg.map_h - 4u));
        seed = seed * 1664525u + 1013904223u; vx = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
        seed = seed * 1664525u + 1013904223u; vy = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
        team = ((i % 10u) == 0u) ? MK_TEAM_PROJECTILE : MK_TEAM_ENEMY;
        mk_spawn_entity(w, px, py, 0.0f, vx, vy, 0.0f, (team == MK_TEAM_PROJECTILE) ? 0.2f : 0.4f,
                        60.0f, 0.0f, team, 0u,
                        team == MK_TEAM_PROJECTILE ? MK_MESH_PROJECTILE : MK_MESH_ENEMY, 1u);
    }
    mk_sync_soa_to_aos(w);
}

static void run_case(uint32_t n_ent, int ticks) {
    MK_Config cfg = { n_ent, 128u, 128u, 64u, 64u, 2.0f, n_ent, MK_MODE_REALTIME };
    size_t req = mk_required_bytes(&cfg, 1);
    void *mem_soa = malloc(req), *mem_aos = malloc(req);
    MK_World ws, wa;
    double t0, t1, ms_soa, ms_aos;

    if (!mem_soa || !mem_aos) { free(mem_soa); free(mem_aos); return; }
    mk_world_init(&ws, &cfg, mem_soa, req, 0);
    mk_world_init(&wa, &cfg, mem_aos, req, 1);
    populate_world(&ws, n_ent);
    populate_world(&wa, n_ent);

    for (int t = 0; t < 5; ++t) {
        mk_cam_orbit(&ws.cam, 0.05f, 0.0f);
        mk_cam_orbit(&wa.cam, 0.05f, 0.0f);
        mk_step_fused_soa(&ws, 1.0f / 60.0f);
        mk_step_baseline_aos(&wa, 1.0f / 60.0f);
    }

    t0 = now_ns();
    for (int t = 0; t < ticks; ++t) {
        mk_cam_orbit(&ws.cam, 0.01f, 0.0f);
        mk_step_fused_soa(&ws, 1.0f / 60.0f);
    }
    t1 = now_ns();
    ms_soa = (t1 - t0) / 1e6 / (double)ticks;

    t0 = now_ns();
    for (int t = 0; t < ticks; ++t) {
        mk_cam_orbit(&wa.cam, 0.01f, 0.0f);
        mk_step_baseline_aos(&wa, 1.0f / 60.0f);
    }
    t1 = now_ns();
    ms_aos = (t1 - t0) / 1e6 / (double)ticks;

    printf("N=%5u | AoS multi-pass: %6.3f ms/tick (%6.1f ns/ent) | 3D SoA monokernel: %6.3f ms/tick (%6.1f ns/ent) | Speedup: %4.2fx | Inst=%u\n",
           n_ent,
           ms_aos, (ms_aos * 1e6) / (double)n_ent,
           ms_soa, (ms_soa * 1e6) / (double)n_ent,
           ms_aos / ms_soa,
           ws.stats.instances_emitted);

    free(mem_soa); free(mem_aos);
}

static void build_nav_map(MK_World *w) {
    uint32_t mw = w->cfg.map_w, mh = w->cfg.map_h;
    for (uint32_t y = 8u; y + 8u < mh; y += 10u) {
        for (uint32_t x = 4u; x + 4u < mw; ++x) {
            if ((x % 12u) < 2u) continue;
            mk_set_tile(w, x, y, ((x + y) & 1u) ? MK_TILE_HIGH_COVER : MK_TILE_LOW_COVER);
        }
    }
    /* Elevated platform and rubble lane */
    for (uint32_t y = mh / 2u - 3u; y <= mh / 2u + 3u; ++y) {
        for (uint32_t x = mw / 2u - 3u; x <= mw / 2u + 3u; ++x) {
            mk_set_tile_height(w, x, y, 1.2f);
        }
    }
    for (uint32_t y = 5u; y + 5u < mh; ++y) {
        mk_set_tile(w, mw / 2u + 5u, y, MK_TILE_DIFFICULT | MK_TILE_WALKABLE);
    }
    /* Sealed wall box for blocked-goal benchmark */
    mk_set_tile(w, mw - 3u, mh - 4u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 5u, mh - 4u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 4u, mh - 3u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 4u, mh - 5u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 3u, mh - 3u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 5u, mh - 3u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 3u, mh - 5u, MK_TILE_HIGH_COVER);
    mk_set_tile(w, mw - 5u, mh - 5u, MK_TILE_HIGH_COVER);
    mk_clear_dirty_atlas_bits(w);
}

static void run_astar_and_los_bench(uint32_t map_sz) {
    MK_Config cfg = { 64u, map_sz, map_sz, map_sz / 2u, map_sz / 2u, 2.0f, 64u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    int32_t path_xy[512];
    float cost = 0.0f;
    volatile uint32_t sink = 0u;
    double t0, t1;
    const int pf_iters = (map_sz <= 40u) ? 500 : 120;
    const int los_iters = 5000;
    int32_t sx = 4, sy = 4;
    int32_t short_gx = 9, short_gy = 7;
    int32_t med_gx = (int32_t)(map_sz / 2u + 7u), med_gy = (int32_t)(map_sz / 2u + 7u);
    int32_t blk_gx = (int32_t)(map_sz - 4u), blk_gy = (int32_t)(map_sz - 4u);

    if (!mem || !mk_world_init(&w, &cfg, mem, req, 0)) { free(mem); return; }
    build_nav_map(&w);

    t0 = now_ns();
    for (int i = 0; i < pf_iters; ++i) {
        sink += mk_find_path(&w, sx, sy, short_gx, short_gy, path_xy, 256u, &cost);
    }
    t1 = now_ns();
    printf("A* %3ux%-3u short   | %7.2f us/query (steps=%u, cost=%.1f)\n",
           map_sz, map_sz, (t1 - t0) / 1e3 / (double)pf_iters,
           mk_find_path(&w, sx, sy, short_gx, short_gy, path_xy, 256u, &cost), cost);

    t0 = now_ns();
    for (int i = 0; i < pf_iters; ++i) {
        sink += mk_find_path(&w, sx, sy, med_gx, med_gy, path_xy, 256u, &cost);
    }
    t1 = now_ns();
    printf("A* %3ux%-3u medium  | %7.2f us/query (steps=%u, cost=%.1f)\n",
           map_sz, map_sz, (t1 - t0) / 1e3 / (double)pf_iters,
           mk_find_path(&w, sx, sy, med_gx, med_gy, path_xy, 256u, &cost), cost);

    t0 = now_ns();
    for (int i = 0; i < pf_iters; ++i) {
        sink += mk_find_path(&w, sx, sy, blk_gx, blk_gy, path_xy, 256u, &cost);
    }
    t1 = now_ns();
    printf("A* %3ux%-3u blocked | %7.2f us/query (steps=%u)\n",
           map_sz, map_sz, (t1 - t0) / 1e3 / (double)pf_iters,
           mk_find_path(&w, sx, sy, blk_gx, blk_gy, path_xy, 256u, &cost));

    t0 = now_ns();
    for (int i = 0; i < los_iters; ++i) {
        float ox = (float)(i & 15) * 0.5f;
        sink += (uint32_t)mk_has_los_3d(&w, 6.5f + ox, 6.5f, 1.5f,
                                        (float)med_gx + 0.5f, (float)med_gy + 0.5f, 2.2f);
    }
    t1 = now_ns();
    printf("LoS3D %3ux%-3u      | %7.1f ns/ray (sink=%u)\n",
           map_sz, map_sz, (t1 - t0) / (double)los_iters, (unsigned)(sink & 0xFFu));
    free(mem);
}

static void run_enemy_ai_bench(void) {
    MK_Config cfg = { 64u, 40u, 40u, 20u, 20u, 2.0f, 64u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&cfg, 0);
    void *mem = malloc(req);
    MK_World w;
    const int batches = 100;
    int total_turns = 0;
    double sum_ns = 0.0;
    volatile int sink = 0;

    if (!mem || !mk_world_init(&w, &cfg, mem, req, 0)) { free(mem); return; }
    for (int b = 0; b < batches; ++b) {
        mk_world_reset(&w);
        build_nav_map(&w);
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t id = mk_spawn_entity(&w, 12.5f + (float)i * 3.0f, 11.5f, 0.0f, 0.0f, 0.0f, 0.0f,
                                          0.4f, 120.0f, 14.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION, MK_MESH_RANGER, 0u);
            w.cold[id].weapon_range = 12.0f;
            w.cold[id].damage = 20.0f;
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint32_t id = mk_spawn_entity(&w, 12.5f + (float)i * 3.0f, 26.5f, 0.0f, 0.0f, 0.0f, 0.0f,
                                          0.4f, 80.0f, 12.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
            w.cold[id].weapon_range = 12.0f;
            w.cold[id].damage = 14.0f;
        }
        mk_tactical_start(&w, 0xBEEFu + (uint32_t)b);
        for (int s = 0; s < 16 && w.tactical.winner_team == 0u; ++s) {
            uint32_t act = mk_tactical_active_unit(&w);
            if (act == UINT32_MAX) break;
            if (w.team[act] == MK_TEAM_ENEMY) {
                double t0 = now_ns();
                sink += mk_tactical_step_enemy_ai(&w, act);
                sum_ns += now_ns() - t0;
                total_turns++;
            }
            mk_tactical_end_turn(&w);
        }
    }
    printf("Tactical AI 4v4 40x40 | %7.2f us/turn (%d turns, sink=%d)\n",
           total_turns > 0 ? (sum_ns / 1e3 / (double)total_turns) : 0.0, total_turns, sink);
    free(mem);
}

int main(void) {
    printf("Monokernel 3D Core Benchmark (128x128 map, continuous orbit, 6-plane cull, MK_Instance=%zuB, MK_EntityAoS=%zuB)\n",
           sizeof(MK_Instance), sizeof(MK_EntityAoS));
    run_case(4096u,  120);
    run_case(16384u, 80);
    run_case(32768u, 50);
    printf("\nA* Pathfinding, 3D LoS & Tactical AI Micro-Benchmarks\n");
    run_astar_and_los_bench(40u);
    run_astar_and_los_bench(128u);
    run_enemy_ai_bench();
    return 0;
}
