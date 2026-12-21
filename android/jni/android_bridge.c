#define _POSIX_C_SOURCE 199309L

#include "monokernel.h"
#include "renderer_gles3.h"
#include "tactical_ui.h"

#include <GLES3/gl3.h>
#include <android/log.h>
#include <jni.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "MonokernelIso", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "MonokernelIso", __VA_ARGS__)

static void         *g_arena = NULL;
static MK_World      g_world;
static MK_Renderer  *g_ren = NULL;
static MK_RenderCaps g_caps;
static int           g_vw = 1280;
static int           g_vh = 720;
static int           g_auto_orbit = 1;
static int           g_realtime_mode = 0;
static int           g_stress_lights = 0;
static int           g_bench_pending = 0;
static uint32_t      g_tac_target = UINT32_MAX;
static int32_t       g_tac_goal_x = -1;
static int32_t       g_tac_goal_y = -1;
static MK_Instance   g_tac_ov[128];
static char          g_tac_msg[160] = "";

static double   g_prev_ms = 0.0;
static double   g_win_start_ms = 0.0;
static uint32_t g_frames = 0u;
static double   g_sim_sum_ms = 0.0;
static double   g_ren_sum_ms = 0.0;
static float    g_last_fps = 0.0f;
static float    g_last_sim_ms = 0.0f;
static float    g_last_ren_ms = 0.0f;
static MK_RenderStats g_last_rs;
static char     g_hud[320] = "Booting...";
static char     g_bench_summary[160] = "";

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void populate_lights(int stress_48) {
    mk_clear_static_lights(&g_world);
    mk_add_static_light(&g_world, 14.5f, 12.6f, 1.8f,  9.0f, 1.00f, 0.62f, 0.24f, 4.2f);
    mk_add_static_light(&g_world, 25.5f, 13.5f, 3.2f, 10.5f, 0.22f, 0.85f, 1.00f, 4.8f);
    mk_add_static_light(&g_world, 18.5f, 19.2f, 2.8f,  9.5f, 1.00f, 0.45f, 0.18f, 3.8f);
    mk_add_static_light(&g_world, 11.4f, 14.0f, 2.2f,  7.5f, 0.95f, 0.22f, 0.22f, 3.2f);
    mk_add_static_light(&g_world, 21.8f, 15.2f, 1.6f,  7.0f, 0.45f, 0.95f, 0.55f, 2.6f);

    if (stress_48) {
        /* 48 overlapping dynamic colored lights covering the whole battlefield */
        uint32_t seed = 0xDEADBEEFu;
        for (uint32_t i = g_world.static_light_count; i < 48u; ++i) {
            float lx, ly, lz, cr, cg, cb;
            seed = seed * 1664525u + 1013904223u; lx = 8.0f + (float)((seed >> 8) % 240u) * 0.1f;
            seed = seed * 1664525u + 1013904223u; ly = 7.0f + (float)((seed >> 8) % 200u) * 0.1f;
            lz = mk_sample_ground_z(&g_world, lx, ly) + 1.6f + (float)(i & 3u) * 0.4f;
            seed = seed * 1664525u + 1013904223u; cr = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
            seed = seed * 1664525u + 1013904223u; cg = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
            seed = seed * 1664525u + 1013904223u; cb = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
            mk_add_static_light(&g_world, lx, ly, lz, 8.5f, cr, cg, cb, 0.85f);
        }
    }
}

static void build_scene(int realtime, int stress_lights) {
    uint32_t seed = 0x517cc1b7u;
    g_realtime_mode = realtime;
    g_stress_lights = stress_lights;
    mk_world_reset(&g_world);
    memset(g_world.tiles, MK_TILE_WALKABLE | MK_TILE_DIRTY_ATLAS, g_world.map_tiles);
    for (uint32_t i = 0u; i < g_world.map_tiles; ++i) {
        g_world.tile_height[i] = 0.0f;
        mk_bitset_set(g_world.atlas_dirty_bits, i);
    }

    for (uint32_t y = 10u; y <= 16u; ++y) {
        for (uint32_t x = 23u; x <= 28u; ++x) {
            mk_set_tile_height(&g_world, x, y, 1.35f);
        }
    }
    for (uint32_t x = 10u; x <= 26u; ++x) {
        if (x < 17u || x > 19u) mk_set_tile(&g_world, x, 19u, MK_TILE_HIGH_COVER);
    }
    for (uint32_t y = 9u; y <= 18u; ++y) mk_set_tile(&g_world, 10u, y, MK_TILE_HIGH_COVER);
    for (uint32_t x = 12u; x <= 16u; ++x) mk_set_tile(&g_world, x, 13u, MK_TILE_LOW_COVER);
    for (uint32_t x = 19u; x <= 22u; ++x) mk_set_tile(&g_world, x, 14u, MK_TILE_LOW_COVER);
    for (uint32_t y = 11u; y <= 16u; ++y) mk_set_tile(&g_world, 21u, y, MK_TILE_DIFFICULT | MK_TILE_WALKABLE);

    mk_spawn_entity(&g_world, 14.5f, 12.1f, 0.0f, 0.2f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(&g_world, 18.2f, 13.4f, 0.0f, 0.0f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(&g_world, 25.5f, 13.2f, mk_sample_ground_z(&g_world, 25.5f, 13.2f), -1.0f, 0.3f, 0.0f,
                    0.42f, 120.0f, 15.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);

    mk_spawn_entity(&g_world, 14.6f, 15.2f, 0.0f, -0.1f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 18.3f, 21.8f, 0.0f,  0.0f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 12.5f, 22.8f, 0.0f,  0.8f, -0.4f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 20.5f, 16.5f, 0.0f, -0.8f, -0.6f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 18.2f, 16.8f, 0.1f, 0.0f, 14.0f, 0.0f, 0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);

    if (realtime) {
        g_world.cfg.mode = MK_MODE_REALTIME;
        for (uint32_t i = 0u; i < 180u; ++i) {
            float rx, ry, vx, vy;
            uint8_t team;
            seed = seed * 1664525u + 1013904223u; rx = 11.5f + (float)((seed >> 8) % 160u) * 0.1f;
            seed = seed * 1664525u + 1013904223u; ry =  8.0f + (float)((seed >> 8) % 160u) * 0.1f;
            if (!(mk_get_tile(&g_world, (int32_t)rx, (int32_t)ry) & MK_TILE_WALKABLE)) continue;
            seed = seed * 1664525u + 1013904223u; vx = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            seed = seed * 1664525u + 1013904223u; vy = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            team = ((i % 6u) == 0u) ? MK_TEAM_PROJECTILE : MK_TEAM_ENEMY;
            mk_spawn_entity(&g_world, rx, ry, mk_sample_ground_z(&g_world, rx, ry),
                            team == MK_TEAM_PROJECTILE ? vx * 4.0f : vx,
                            team == MK_TEAM_PROJECTILE ? vy * 4.0f : vy,
                            0.0f, team == MK_TEAM_PROJECTILE ? 0.22f : 0.42f,
                            50.0f, 0.0f, team, 0u,
                            team == MK_TEAM_PROJECTILE ? MK_MESH_PROJECTILE : MK_MESH_ENEMY, 1u);
        }
    } else {
        g_world.cfg.mode = MK_MODE_TACTICAL;
        mk_tac_ui_tune_and_start(&g_world, 0x1337u);
    }

    g_tac_target = UINT32_MAX;
    g_tac_goal_x = -1;
    g_tac_goal_y = -1;
    g_tac_msg[0] = '\0';

    populate_lights(stress_lights);
    mk_cam_init_default(&g_world.cam, 18.0f, 15.0f, 0.35f, (float)g_vw / (float)g_vh);
    g_world.stats.dirty_tiles = g_world.map_tiles;
}

static void sync_tactical_overlay(void) {
    if (!g_ren) return;
    if (g_realtime_mode) {
        mk_renderer_set_overlay(g_ren, NULL, 0u);
        g_tac_msg[0] = '\0';
        return;
    }
    {
        uint32_t ov_n = mk_tac_ui_build_overlay(&g_world, g_tac_target, g_tac_goal_x, g_tac_goal_y,
                                                g_tac_ov, 128u, g_tac_msg, sizeof(g_tac_msg));
        mk_renderer_set_overlay(g_ren, g_tac_ov, ov_n);
    }
}

static const char *path_name(int p) {
    if (p == MK_PATH_MALI_FPK)      return "MALI_FPK";
    if (p == MK_PATH_PLS_CLUSTERED) return "PLS+GRID";
    if (p == MK_PATH_PLS_DEFERRED)  return "PLS";
    if (p == MK_PATH_FWD_CLUSTERED) return "FWD+GRID";
    return "FWD";
}

static void run_gpu_ab_bench(void) {
    int saved_mode = g_realtime_mode;
    int saved_lgt  = g_stress_lights;
    MK_RenderPath saved_path = mk_renderer_get_path(g_ren);
    const int frames = 40;
    double fwd_ms = 0.0, fwdg_ms = 0.0, pls_ms = 0.0, grid_ms = 0.0, mali_ms = 0.0;
    double mali_sub_ms = 0.0, grid_sub_ms = 0.0;
    uint32_t mali_draws = 0u, grid_draws = 0u;
    MK_RenderStats rs;

    /* Heavy overdraw + 48 dynamic overlapping point lights stress test */
    build_scene(1, 1);
    mk_renderer_set_overlay(g_ren, NULL, 0u);
    g_world.cam.pitch = 0.42f;
    g_world.cam.distance = 17.5f;
    mk_cam_update(&g_world.cam);
    mk_step_fused_soa(&g_world, 1.0f / 60.0f);

    /* 1. Forward 48 lights (brute force) */
    mk_renderer_set_path(g_ren, MK_PATH_FORWARD);
    for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
    {
        double t0 = now_ms();
        for (int i = 0; i < frames; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
        fwd_ms = (now_ms() - t0) / (double)frames;
    }

    /* 2. Forward+ clustered top-8 light grid (AMD_IGPU FP16 reference) */
    if (mk_renderer_set_path(g_ren, MK_PATH_FWD_CLUSTERED)) {
        for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
        {
            double t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            fwdg_ms = (now_ms() - t0) / (double)frames;
        }
    }

    if (g_caps.pls_ready) {
        /* 3. On-chip PLS Deferred 48 lights (brute force, highp) */
        mk_renderer_set_path(g_ren, MK_PATH_PLS_DEFERRED);
        for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
        {
            double t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            pls_ms = (now_ms() - t0) / (double)frames;
        }

        /* 4. On-chip PLS Deferred + 12.8KB Top-8 Light Cluster Grid + FP16 ALU (previous baseline) */
        mk_renderer_set_path(g_ren, MK_PATH_PLS_CLUSTERED);
        for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
        {
            double t0 = now_ms(), sub = 0.0;
            for (int i = 0; i < frames; ++i) {
                double s0 = now_ms();
                mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                sub += now_ms() - s0;
                glFinish();
            }
            grid_ms = (now_ms() - t0) / (double)frames;
            grid_sub_ms = sub / (double)frames;
            grid_draws = rs.draw_calls;
        }
    }

    /* 5. Specialized Mali-G57 MC2 FPK Forward+ Clustered FP16 kernel */
    if (mk_renderer_set_path(g_ren, MK_PATH_MALI_FPK)) {
        for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
        {
            double t0 = now_ms(), sub = 0.0;
            for (int i = 0; i < frames; ++i) {
                double s0 = now_ms();
                mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                sub += now_ms() - s0;
                glFinish();
            }
            mali_ms = (now_ms() - t0) / (double)frames;
            mali_sub_ms = sub / (double)frames;
            mali_draws = rs.draw_calls;
        }
        {
            double zpre_ms = 0.0, zsub = 0.0;
            uint32_t zdraws = 0u;
            mk_renderer_set_flags(g_ren, MK_RF_DEPTH_PREPASS);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms();
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    zsub += now_ms() - s0;
                    glFinish();
                }
                zpre_ms = (now_ms() - t0) / (double)frames;
                zsub /= (double)frames;
                zdraws = rs.draw_calls;
            }
            mk_renderer_set_flags(g_ren, MK_RF_NONE);
            LOGI("GPU_BENCH MALI_ZPRE=%.2fms (sub=%.2f draws=%u vs MALI=%.2fms) | %dx%d | pitch=0.42 | err=0x%x",
                 zpre_ms, zsub, zdraws, mali_ms, g_vw, g_vh, (unsigned)glGetError());

            mk_renderer_set_flags(g_ren, MK_RF_TOP4_LIGHTS);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms(), g4sub = 0.0;
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    g4sub += now_ms() - s0;
                    glFinish();
                }
                double g4_ms = (now_ms() - t0) / (double)frames;
                g4sub /= (double)frames;
                LOGI("GPU_BENCH MALI_G4=%.2fms (%.1f fps, %.2fx vs FWD, sub=%.2f draws=%u up=%u) | %dx%d | pitch=0.42 | err=0x%x",
                     g4_ms, 1000.0 / g4_ms, fwd_ms / (g4_ms > 0.001 ? g4_ms : 0.001),
                     g4sub, rs.draw_calls, rs.tex_uploads, g_vw, g_vh, (unsigned)glGetError());
            }

            mk_renderer_set_flags(g_ren, MK_RF_SHADOWS);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms(), shsub = 0.0;
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    shsub += now_ms() - s0;
                    glFinish();
                }
                double sh_ms = (now_ms() - t0) / (double)frames;
                shsub /= (double)frames;
                LOGI("GPU_BENCH MALI_SHD=%.2fms (%.1f fps, %.2fx vs FWD, delta=%+.2fms, sub=%.2f draws=%u up=%u) | %dx%d | pitch=0.42 | err=0x%x",
                     sh_ms, 1000.0 / sh_ms, fwd_ms / (sh_ms > 0.001 ? sh_ms : 0.001),
                     sh_ms - mali_ms, shsub, rs.draw_calls, rs.tex_uploads, g_vw, g_vh, (unsigned)glGetError());
            }
            mk_renderer_set_flags(g_ren, MK_RF_SHADOWS | MK_RF_SHADOWS_INST);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms(), sisub = 0.0;
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    sisub += now_ms() - s0;
                    glFinish();
                }
                double si_ms = (now_ms() - t0) / (double)frames;
                sisub /= (double)frames;
                LOGI("GPU_BENCH MALI_SHDI=%.2fms (%.1f fps, %.2fx vs FWD, delta=%+.2fms, sub=%.2f draws=%u up=%u) | %dx%d | pitch=0.42 | err=0x%x",
                     si_ms, 1000.0 / si_ms, fwd_ms / (si_ms > 0.001 ? si_ms : 0.001),
                     si_ms - mali_ms, sisub, rs.draw_calls, rs.tex_uploads, g_vw, g_vh, (unsigned)glGetError());
            }
            mk_renderer_set_flags(g_ren, MK_RF_SHADOWS | MK_RF_SHADOWS_HIGH);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms(), sh1sub = 0.0;
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    sh1sub += now_ms() - s0;
                    glFinish();
                }
                double sh1_ms = (now_ms() - t0) / (double)frames;
                sh1sub /= (double)frames;
                LOGI("GPU_BENCH MALI_SHD1K=%.2fms (%.1f fps, %.2fx vs FWD, delta=%+.2fms, sub=%.2f draws=%u up=%u) | %dx%d | pitch=0.42 | err=0x%x",
                     sh1_ms, 1000.0 / sh1_ms, fwd_ms / (sh1_ms > 0.001 ? sh1_ms : 0.001),
                     sh1_ms - mali_ms, sh1sub, rs.draw_calls, rs.tex_uploads, g_vw, g_vh, (unsigned)glGetError());
            }
            mk_renderer_set_flags(g_ren, MK_RF_SHADOWS | MK_RF_SHADOWS_HIGH | MK_RF_SHADOWS_INST);
            for (int i = 0; i < 4; ++i) { mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs); glFinish(); }
            {
                double t0 = now_ms(), s1isub = 0.0;
                for (int i = 0; i < frames; ++i) {
                    double s0 = now_ms();
                    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &rs);
                    s1isub += now_ms() - s0;
                    glFinish();
                }
                double s1i_ms = (now_ms() - t0) / (double)frames;
                s1isub /= (double)frames;
                LOGI("GPU_BENCH MALI_SHD1KI=%.2fms (%.1f fps, %.2fx vs FWD, delta=%+.2fms, sub=%.2f draws=%u up=%u) | %dx%d | pitch=0.42 | err=0x%x",
                     s1i_ms, 1000.0 / s1i_ms, fwd_ms / (s1i_ms > 0.001 ? s1i_ms : 0.001),
                     s1i_ms - mali_ms, s1isub, rs.draw_calls, rs.tex_uploads, g_vw, g_vh, (unsigned)glGetError());
            }
            mk_renderer_set_flags(g_ren, MK_RF_NONE);
        }
    }

    snprintf(g_bench_summary, sizeof(g_bench_summary),
             "48L(%u) %uint: FWD %.1f | FWD+G8 %.1f | PLS %.1f | PLS+G8 %.1f | MALI %.1fms (%.2fx vs FWD, %.2fx vs PLS+G8)",
             rs.lights_used, rs.instances_drawn, fwd_ms, fwdg_ms, pls_ms, grid_ms, mali_ms,
             fwd_ms / (mali_ms > 0.001 ? mali_ms : 0.001),
             grid_ms > 0.001 ? grid_ms / (mali_ms > 0.001 ? mali_ms : 0.001) : 0.0);

    LOGI("GPU_BENCH %s | %dx%d | pitch=0.42 | sub(pls=%.2f mali=%.2f) draws(pls=%u mali=%u) up=%u err=0x%x",
         g_bench_summary, g_vw, g_vh, grid_sub_ms, mali_sub_ms, grid_draws, mali_draws, rs.tex_uploads, (unsigned)glGetError());

    build_scene(saved_mode, saved_lgt);
    mk_renderer_set_path(g_ren, saved_path);
    sync_tactical_overlay();
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeInit(JNIEnv *env, jclass clazz) {
    MK_Config wcfg = { 4096u, 40u, 40u, 20u, 20u, 2.0f, 4096u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&wcfg, 0);
    (void)env; (void)clazz;

    if (g_ren) { mk_renderer_destroy(g_ren); g_ren = NULL; }
    if (!g_arena) {
        g_arena = malloc(req);
        if (!g_arena || !mk_world_init(&g_world, &wcfg, g_arena, req, 0)) {
            LOGE("mk_world_init failed (req=%zu)", req);
            return;
        }
        build_scene(0, 0);
    } else {
        g_world.stats.dirty_tiles = g_world.map_tiles;
    }

    g_ren = mk_renderer_create(wcfg.max_instances, wcfg.map_w, wcfg.map_h, &g_caps);
    if (!g_ren) {
        LOGE("mk_renderer_create failed");
        return;
    }
    sync_tactical_overlay();

    g_prev_ms = g_win_start_ms = now_ms();
    g_frames = 0u; g_sim_sum_ms = 0.0; g_ren_sum_ms = 0.0;
    LOGI("GLES3 Ready: %s | %s | fb_fetch=%d pls=%d pls_ready=%d aniso=%d | path=%s | arena=%zuB",
         g_caps.renderer_str, g_caps.version_str,
         g_caps.has_fb_fetch, g_caps.has_pls, g_caps.pls_ready, g_caps.has_anisotropy,
         path_name(mk_renderer_get_path(g_ren)),
         g_world.arena_used);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeResize(JNIEnv *env, jclass clazz, jint width, jint height) {
    (void)env; (void)clazz;
    g_vw = width > 1 ? width : 1;
    g_vh = height > 1 ? height : 1;
    if (g_arena) {
        g_world.cam.aspect = (float)g_vw / (float)g_vh;
        mk_cam_update(&g_world.cam);
    }
    LOGI("Resize %dx%d", g_vw, g_vh);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeDraw(JNIEnv *env, jclass clazz) {
    double t0, t1, t2, dt;
    (void)env; (void)clazz;
    if (!g_ren) return;

    if (g_bench_pending) {
        g_bench_pending = 0;
        run_gpu_ab_bench();
        g_prev_ms = g_win_start_ms = now_ms();
        g_frames = 0u; g_sim_sum_ms = 0.0; g_ren_sum_ms = 0.0;
    }

    t0 = now_ms();
    dt = (t0 - g_prev_ms) * 0.001;
    g_prev_ms = t0;
    if (dt <= 0.0 || dt > 0.05) dt = 1.0 / 60.0;

    if (g_auto_orbit) {
        mk_cam_orbit(&g_world.cam, (float)dt * 0.35f, 0.0f);
    }
    mk_step_fused_soa(&g_world, (float)dt);
    t1 = now_ms();
    mk_renderer_render(g_ren, &g_world, g_vw, g_vh, &g_last_rs);
    t2 = now_ms();

    g_sim_sum_ms += (t1 - t0);
    g_ren_sum_ms += (t2 - t1);
    g_frames++;

    if (t2 - g_win_start_ms >= 1000.0 && g_frames > 0u) {
        double elapsed_s = (t2 - g_win_start_ms) * 0.001;
        const char *pn = path_name(g_last_rs.active_path);
        const char *tier = (mk_renderer_get_flags(g_ren) & MK_RF_TOP4_LIGHTS) ? "G4" : "G8";
        g_last_fps    = (float)((double)g_frames / elapsed_s);
        g_last_sim_ms = (float)(g_sim_sum_ms / (double)g_frames);
        g_last_ren_ms = (float)(g_ren_sum_ms / (double)g_frames);
        snprintf(g_hud, sizeof(g_hud),
                 "%.1f FPS | %s/%s | %s | L=%u\ndraws=%u inst=%u sim=%.3fms sub=%.2fms\n%s",
                 g_last_fps, pn, tier, g_realtime_mode ? "ACTION" : "TACTICAL", g_last_rs.lights_used,
                 g_last_rs.draw_calls, g_last_rs.instances_drawn, g_last_sim_ms, g_last_ren_ms,
                 (!g_realtime_mode && g_tac_msg[0]) ? g_tac_msg
                 : (g_bench_summary[0] ? g_bench_summary : "tap BENCH for FWD vs PLS GPU test"));
        LOGI("PERF %.1f fps | path=%s/%s | mode=%s | lights=%u draws=%u inst=%u markers=%u up=%u sim=%.3fms submit=%.3fms err=0x%x",
             g_last_fps, pn, tier, g_realtime_mode ? "action" : "tactical", g_last_rs.lights_used,
             g_last_rs.draw_calls, g_last_rs.instances_drawn, g_last_rs.marker_instances,
             g_last_rs.tex_uploads, g_last_sim_ms, g_last_ren_ms, (unsigned)glGetError());
        g_win_start_ms = t2;
        g_frames = 0u;
        g_sim_sum_ms = 0.0;
        g_ren_sum_ms = 0.0;
    }
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeOrbit(JNIEnv *env, jclass clazz, jfloat dYaw, jfloat dPitch) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    g_auto_orbit = 0;
    mk_cam_orbit(&g_world.cam, dYaw, dPitch);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeZoom(JNIEnv *env, jclass clazz, jfloat factor) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    mk_cam_zoom(&g_world.cam, factor);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativePan(JNIEnv *env, jclass clazz, jfloat dRight, jfloat dForward) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    mk_cam_pan_local(&g_world.cam, dRight, dForward, (float)g_world.cfg.map_w, (float)g_world.cfg.map_h);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeTap(JNIEnv *env, jclass clazz, jfloat nx, jfloat ny) {
    float hit[3];
    (void)env; (void)clazz;
    if (!g_arena) return;
    if (!g_realtime_mode) {
        if (!mk_tac_ui_pick_world(&g_world, nx, ny, hit)) return;
        {
            uint32_t act = mk_tactical_active_unit(&g_world);
            uint32_t enemy = mk_tac_ui_find_enemy(&g_world, hit[0], hit[1], 1.1f);
            if (g_world.tactical.winner_team != 0u) return;
            if (enemy != UINT32_MAX && act != UINT32_MAX && g_world.team[act] == MK_TEAM_SQUAD) {
                if (g_tac_target == enemy) {
                    int res = mk_tactical_attack(&g_world, act, enemy);
                    if (res != 0) {
                        mk_tac_ui_spawn_tracer(&g_world, act, enemy);
                        g_tac_target = (res == 2) ? UINT32_MAX : enemy;
                        g_tac_goal_x = -1; g_tac_goal_y = -1;
                        sync_tactical_overlay();
                        snprintf(g_tac_msg, sizeof(g_tac_msg), "R%u U%u -> E%u %s (AP%.1f)",
                                 g_world.tactical.round_index, act, enemy,
                                 res == 2 ? "KILL!" : (res == 1 ? "HIT" : "MISS"), g_world.cold[act].ap);
                        if (g_world.tactical.winner_team == MK_TEAM_SQUAD) {
                            snprintf(g_tac_msg, sizeof(g_tac_msg), "VICTORY in R%u! tap RST", g_world.tactical.round_index);
                        }
                    } else {
                        sync_tactical_overlay();
                        snprintf(g_tac_msg, sizeof(g_tac_msg), "R%u U%u: cannot fire E%u", g_world.tactical.round_index, act, enemy);
                    }
                } else {
                    g_tac_target = enemy;
                    g_tac_goal_x = -1; g_tac_goal_y = -1;
                    sync_tactical_overlay();
                }
                LOGI("TAC TAP enemy=%u msg=%s", enemy, g_tac_msg);
            } else if (act != UINT32_MAX && g_world.team[act] == MK_TEAM_SQUAD) {
                int32_t gx = (int32_t)hit[0], gy = (int32_t)hit[1];
                if (gx == g_tac_goal_x && gy == g_tac_goal_y) {
                    if (mk_tactical_move(&g_world, act, gx, gy)) {
                        g_tac_target = UINT32_MAX; g_tac_goal_x = -1; g_tac_goal_y = -1;
                        sync_tactical_overlay();
                        snprintf(g_tac_msg, sizeof(g_tac_msg), "R%u U%u moved (%d,%d) AP%.1f",
                                 g_world.tactical.round_index, act, gx, gy, g_world.cold[act].ap);
                    } else {
                        snprintf(g_tac_msg, sizeof(g_tac_msg), "R%u U%u: blocked or low AP", g_world.tactical.round_index, act);
                    }
                } else if (mk_get_tile(&g_world, gx, gy) & MK_TILE_WALKABLE) {
                    g_tac_target = UINT32_MAX;
                    g_tac_goal_x = gx; g_tac_goal_y = gy;
                    sync_tactical_overlay();
                }
                LOGI("TAC TAP tile=(%d,%d) msg=%s", gx, gy, g_tac_msg);
            }
        }
        return;
    }
    if (mk_cam_pick_ground(&g_world.cam, nx, ny, 0.0f, hit)) {
        if (mk_get_tile(&g_world, (int32_t)hit[0], (int32_t)hit[1]) & MK_TILE_WALKABLE) {
            float dx = hit[0] - g_world.px[0], dy = hit[1] - g_world.py[0];
            float dl = sqrtf(dx * dx + dy * dy);
            g_world.yaw[0] = (dl > 0.05f) ? atan2f(dy, dx) : g_world.yaw[0];
            g_world.px[0]  = hit[0];
            g_world.py[0]  = hit[1];
            g_world.pz[0]  = mk_sample_ground_z(&g_world, hit[0], hit[1]);
            if (dl > 0.1f) {
                mk_spawn_entity(&g_world, g_world.px[0], g_world.py[0], g_world.pz[0] + 0.1f,
                                (dx / dl) * 16.0f, (dy / dl) * 16.0f, 0.0f,
                                0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
            }
            LOGI("TAP pick=(%.2f, %.2f, %.2f)", hit[0], hit[1], hit[2]);
        }
    }
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleMode(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    build_scene(!g_realtime_mode, g_stress_lights);
    sync_tactical_overlay();
    LOGI("Switched mode -> %s", g_realtime_mode ? "ACTION" : "TACTICAL");
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeEndTurn(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    if (!g_arena || g_realtime_mode) return;
    g_tac_target = UINT32_MAX;
    g_tac_goal_x = -1; g_tac_goal_y = -1;
    mk_tac_ui_end_turn_and_ai(&g_world, g_tac_msg, sizeof(g_tac_msg));
    {
        uint32_t ov_n = mk_tac_ui_build_overlay(&g_world, g_tac_target, g_tac_goal_x, g_tac_goal_y,
                                                g_tac_ov, 128u, NULL, 0u);
        if (g_ren) mk_renderer_set_overlay(g_ren, g_tac_ov, ov_n);
    }
    LOGI("TAC END TURN -> %s", g_tac_msg);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeResetTactical(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    build_scene(0, g_stress_lights);
    sync_tactical_overlay();
    LOGI("TAC RESET -> %s", g_tac_msg);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleAutoOrbit(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    g_auto_orbit = !g_auto_orbit;
    LOGI("Auto-orbit -> %d", g_auto_orbit);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeTogglePath(JNIEnv *env, jclass clazz) {
    MK_RenderPath cur, next;
    (void)env; (void)clazz;
    if (!g_ren) return;
    cur = mk_renderer_get_path(g_ren);
    if (cur == MK_PATH_FORWARD) next = MK_PATH_PLS_DEFERRED;
    else if (cur == MK_PATH_PLS_DEFERRED) next = MK_PATH_PLS_CLUSTERED;
    else if (cur == MK_PATH_PLS_CLUSTERED) next = MK_PATH_MALI_FPK;
    else next = MK_PATH_FORWARD;
    mk_renderer_set_path(g_ren, next);
    LOGI("Switched path -> %s", path_name(mk_renderer_get_path(g_ren)));
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleLights(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    if (!g_arena) return;
    g_stress_lights = !g_stress_lights;
    populate_lights(g_stress_lights);
    LOGI("Stress lights -> %d (static=%u)", g_stress_lights, g_world.static_light_count);
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleTop4(JNIEnv *env, jclass clazz) {
    uint32_t f;
    (void)env; (void)clazz;
    if (!g_ren) return;
    f = mk_renderer_get_flags(g_ren) ^ MK_RF_TOP4_LIGHTS;
    mk_renderer_set_flags(g_ren, f);
    LOGI("Light cluster tier -> %s", (f & MK_RF_TOP4_LIGHTS) ? "G4 (top-4)" : "G8 (top-8)");
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleShadows(JNIEnv *env, jclass clazz) {
    uint32_t f;
    (void)env; (void)clazz;
    if (!g_ren) return;
    f = mk_renderer_get_flags(g_ren) ^ MK_RF_SHADOWS;
    mk_renderer_set_flags(g_ren, f);
    LOGI("Directional sun shadows -> %s", (f & MK_RF_SHADOWS) ? "ON" : "OFF");
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeRunBench(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    g_bench_pending = 1;
}

JNIEXPORT jint JNICALL
Java_dev_monokernel_iso_MainActivity_nativeGetUiState(JNIEnv *env, jclass clazz) {
    int st = 0;
    (void)env; (void)clazz;
    if (g_realtime_mode) st |= 1;
    if (g_stress_lights) st |= 2;
    if (g_ren && (mk_renderer_get_flags(g_ren) & MK_RF_TOP4_LIGHTS)) st |= 4;
    if (g_auto_orbit)    st |= 8;
    if (g_ren)           st |= ((int)mk_renderer_get_path(g_ren) & 0xF) << 4;
    if (g_ren && (mk_renderer_get_flags(g_ren) & MK_RF_SHADOWS)) st |= 256;
    if (!g_realtime_mode && g_arena && g_world.tactical.winner_team != 0u) st |= 512;
    return (jint)st;
}

JNIEXPORT jstring JNICALL
Java_dev_monokernel_iso_MainActivity_nativeGetHudText(JNIEnv *env, jclass clazz) {
    (void)clazz;
    return (*env)->NewStringUTF(env, g_hud);
}
