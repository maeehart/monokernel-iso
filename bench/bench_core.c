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

int main(void) {
    printf("Monokernel 3D Core Benchmark (128x128 map, continuous orbit, 6-plane cull, MK_Instance=%zuB, MK_EntityAoS=%zuB)\n",
           sizeof(MK_Instance), sizeof(MK_EntityAoS));
    run_case(4096u,  120);
    run_case(16384u, 80);
    run_case(32768u, 50);
    return 0;
}
