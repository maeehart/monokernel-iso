#define _POSIX_C_SOURCE 199309L

#include "monokernel.h"
#include "renderer_gles3.h"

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

static double   g_prev_ms = 0.0;
static double   g_win_start_ms = 0.0;
static uint32_t g_frames = 0u;
static double   g_sim_sum_ms = 0.0;
static double   g_ren_sum_ms = 0.0;
static float    g_last_fps = 0.0f;
static float    g_last_sim_ms = 0.0f;
static float    g_last_ren_ms = 0.0f;
static MK_RenderStats g_last_rs;
static char     g_hud[256] = "Booting...";

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void build_scene(int realtime) {
    uint32_t seed = 0x517cc1b7u;
    g_realtime_mode = realtime;
    mk_world_reset(&g_world);
    memset(g_world.tiles, MK_TILE_WALKABLE | MK_TILE_DIRTY_ATLAS, g_world.map_tiles);
    for (uint32_t i = 0u; i < g_world.map_tiles; ++i) {
        g_world.tile_height[i] = 0.0f;
        mk_bitset_set(g_world.atlas_dirty_bits, i);
    }

    /* Elevated sniper overlook deck */
    for (uint32_t y = 10u; y <= 16u; ++y) {
        for (uint32_t x = 23u; x <= 28u; ++x) {
            mk_set_tile_height(&g_world, x, y, 1.35f);
        }
    }
    /* High-cover bunker walls with doorway */
    for (uint32_t x = 10u; x <= 26u; ++x) {
        if (x < 17u || x > 19u) mk_set_tile(&g_world, x, 19u, MK_TILE_HIGH_COVER);
    }
    for (uint32_t y = 9u; y <= 18u; ++y) mk_set_tile(&g_world, 10u, y, MK_TILE_HIGH_COVER);
    /* Low-cover crates/sandbags */
    for (uint32_t x = 12u; x <= 16u; ++x) mk_set_tile(&g_world, x, 13u, MK_TILE_LOW_COVER);
    for (uint32_t x = 19u; x <= 22u; ++x) mk_set_tile(&g_world, x, 14u, MK_TILE_LOW_COVER);
    for (uint32_t y = 11u; y <= 16u; ++y) mk_set_tile(&g_world, 21u, y, MK_TILE_DIFFICULT | MK_TILE_WALKABLE);

    /* Squad */
    mk_spawn_entity(&g_world, 14.5f, 12.1f, 0.0f, 0.2f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(&g_world, 18.2f, 13.4f, 0.0f, 0.0f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(&g_world, 25.5f, 13.2f, mk_sample_ground_z(&g_world, 25.5f, 13.2f), -1.0f, 0.3f, 0.0f,
                    0.42f, 120.0f, 15.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);

    /* Core enemies */
    mk_spawn_entity(&g_world, 14.6f, 15.2f, 0.0f, -0.1f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 18.3f, 21.8f, 0.0f,  0.0f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 12.5f, 22.8f, 0.0f,  0.8f, -0.4f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 20.5f, 16.5f, 0.0f, -0.8f, -0.6f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(&g_world, 18.2f, 16.8f, 0.1f, 0.0f, 14.0f, 0.0f, 0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);

    if (realtime) {
        g_world.cfg.mode = MK_MODE_REALTIME;
        for (uint32_t i = 0u; i < 120u; ++i) {
            float rx, ry, vx, vy;
            uint8_t team;
            seed = seed * 1664525u + 1013904223u; rx = 11.5f + (float)((seed >> 8) % 160u) * 0.1f;
            seed = seed * 1664525u + 1013904223u; ry =  8.0f + (float)((seed >> 8) % 160u) * 0.1f;
            if (!(mk_get_tile(&g_world, (int32_t)rx, (int32_t)ry) & MK_TILE_WALKABLE)) continue;
            seed = seed * 1664525u + 1013904223u; vx = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            seed = seed * 1664525u + 1013904223u; vy = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            team = ((i % 5u) == 0u) ? MK_TEAM_PROJECTILE : MK_TEAM_ENEMY;
            mk_spawn_entity(&g_world, rx, ry, mk_sample_ground_z(&g_world, rx, ry),
                            team == MK_TEAM_PROJECTILE ? vx * 4.0f : vx,
                            team == MK_TEAM_PROJECTILE ? vy * 4.0f : vy,
                            0.0f, team == MK_TEAM_PROJECTILE ? 0.22f : 0.42f,
                            50.0f, 0.0f, team, 0u,
                            team == MK_TEAM_PROJECTILE ? MK_MESH_PROJECTILE : MK_MESH_ENEMY, 1u);
        }
    } else {
        g_world.cfg.mode = MK_MODE_TACTICAL;
    }

    mk_cam_init_default(&g_world.cam, 18.0f, 15.0f, 0.35f, (float)g_vw / (float)g_vh);
    g_world.stats.dirty_tiles = g_world.map_tiles;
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
        build_scene(0);
    } else {
        /* Force terrain VBO recreation for fresh GL context */
        g_world.stats.dirty_tiles = g_world.map_tiles;
    }

    g_ren = mk_renderer_create(wcfg.max_instances, wcfg.map_w, wcfg.map_h, &g_caps);
    if (!g_ren) {
        LOGE("mk_renderer_create failed");
        return;
    }

    g_prev_ms = g_win_start_ms = now_ms();
    g_frames = 0u; g_sim_sum_ms = 0.0; g_ren_sum_ms = 0.0;
    LOGI("GLES3 Ready: %s | %s | fb_fetch=%d pls=%d aniso=%d | arena=%zuB",
         g_caps.renderer_str, g_caps.version_str,
         g_caps.has_fb_fetch, g_caps.has_pls, g_caps.has_anisotropy,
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
        g_last_fps    = (float)((double)g_frames / elapsed_s);
        g_last_sim_ms = (float)(g_sim_sum_ms / (double)g_frames);
        g_last_ren_ms = (float)(g_ren_sum_ms / (double)g_frames);
        snprintf(g_hud, sizeof(g_hud),
                 "%.1f FPS | %s | draws=%u inst=%u\nsim=%.3fms cpu_submit=%.3fms rebuilds=%u\n%dx%d | fb_fetch=%d pls=%d",
                 g_last_fps, g_realtime_mode ? "ACTION" : "TACTICAL",
                 g_last_rs.draw_calls, g_last_rs.instances_drawn,
                 g_last_sim_ms, g_last_ren_ms, g_last_rs.terrain_rebuilds,
                 g_vw, g_vh, g_caps.has_fb_fetch, g_caps.has_pls);
        LOGI("PERF %.1f fps | mode=%s | draws=%u inst=%u markers=%u tris=%u rebuilds=%u sim=%.3fms submit=%.3fms",
             g_last_fps, g_realtime_mode ? "action" : "tactical",
             g_last_rs.draw_calls, g_last_rs.instances_drawn, g_last_rs.marker_instances,
             g_last_rs.terrain_tris, g_last_rs.terrain_rebuilds, g_last_sim_ms, g_last_ren_ms);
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
    build_scene(!g_realtime_mode);
    LOGI("Switched mode -> %s", g_realtime_mode ? "ACTION" : "TACTICAL");
}

JNIEXPORT void JNICALL
Java_dev_monokernel_iso_MainActivity_nativeToggleAutoOrbit(JNIEnv *env, jclass clazz) {
    (void)env; (void)clazz;
    g_auto_orbit = !g_auto_orbit;
    LOGI("Auto-orbit -> %d", g_auto_orbit);
}

JNIEXPORT jstring JNICALL
Java_dev_monokernel_iso_MainActivity_nativeGetHudText(JNIEnv *env, jclass clazz) {
    (void)clazz;
    return (*env)->NewStringUTF(env, g_hud);
}
