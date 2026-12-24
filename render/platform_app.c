#define _POSIX_C_SOURCE 199309L

#include "monokernel.h"
#include "renderer_gles3.h"
#include "tactical_ui.h"

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Monokernel 3D App Shell:
 *   --headless --shots <dir>   Renders 4 rotated 3D verification frames via EGL pbuffer/FBO.
 *   (default)                  Opens interactive 1280x720 X11 + EGL window:
 *                                WASD        camera-relative pan
 *                                Q / E       360-deg 3D yaw orbit (or right-mouse drag)
 *                                R / F       3D pitch tilt
 *                                Wheel +/-   zoom
 *                                Left-click  3D ground ray-pick (moves squad leader!)
 *                                Space       fire tracer burst toward picked target
 *                                M / Tab     toggle Tactical (Wasteland 3) <-> Real-Time Action
 *                                Esc         quit
 */

#define WIN_W 960
#define WIN_H 540

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void build_compound_3d(MK_World *w, int realtime_skirmish) {
    uint32_t seed = 0x517cc1b7u;
    mk_world_reset(w);
    memset(w->tiles, MK_TILE_WALKABLE | MK_TILE_DIRTY_ATLAS, w->map_tiles);
    for (uint32_t i = 0u; i < w->map_tiles; ++i) {
        w->tile_height[i] = 0.0f;
        mk_bitset_set(w->atlas_dirty_bits, i);
    }

    /* Elevated sniper overlook deck on the east side (proves true 3D elevation + LoS!) */
    for (uint32_t y = 10u; y <= 16u; ++y) {
        for (uint32_t x = 23u; x <= 28u; ++x) {
            mk_set_tile_height(w, x, y, 1.35f);
        }
    }
    /* Perimeter high-cover concrete bunker walls with doorway at x=17..19 */
    for (uint32_t x = 10u; x <= 26u; ++x) {
        if (x < 17u || x > 19u) mk_set_tile(w, x, 19u, MK_TILE_HIGH_COVER);
    }
    for (uint32_t y = 9u; y <= 18u; ++y) mk_set_tile(w, 10u, y, MK_TILE_HIGH_COVER);
    /* Low-cover sandbag barricades (blocks movement, grants cover, allows sight over!) */
    for (uint32_t x = 12u; x <= 16u; ++x) mk_set_tile(w, x, 13u, MK_TILE_LOW_COVER);
    for (uint32_t x = 19u; x <= 22u; ++x) mk_set_tile(w, x, 14u, MK_TILE_LOW_COVER);
    /* Difficult rubble lane */
    for (uint32_t y = 11u; y <= 16u; ++y) mk_set_tile(w, 21u, y, MK_TILE_DIFFICULT | MK_TILE_WALKABLE);

    /* Squad (IDs 0..2) */
    mk_spawn_entity(w, 14.5f, 12.1f, 0.0f, 0.2f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(w, 18.2f, 13.4f, 0.0f, 0.0f, 1.0f, 0.0f, 0.42f, 120.0f, 12.5f,
                    MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);
    mk_spawn_entity(w, 25.5f, 13.2f, mk_sample_ground_z(w, 25.5f, 13.2f), -1.0f, 0.3f, 0.0f,
                    0.42f, 120.0f, 15.0f, MK_TEAM_SQUAD, MK_ENT_HAS_VISION | MK_ENT_SELECTABLE, MK_MESH_RANGER, 0u);

    /* Enemies: behind low cover, outside doorway, hidden behind solid wall, flanking deck */
    mk_spawn_entity(w, 14.6f, 15.2f, 0.0f, -0.1f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(w, 18.3f, 21.8f, 0.0f,  0.0f, -1.0f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(w, 12.5f, 22.8f, 0.0f,  0.8f, -0.4f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);
    mk_spawn_entity(w, 20.5f, 16.5f, 0.0f, -0.8f, -0.6f, 0.0f, 0.45f, 65.0f, 0.0f, MK_TEAM_ENEMY, 0u, MK_MESH_ENEMY, 1u);

    /* Tracer bolt */
    mk_spawn_entity(w, 18.2f, 16.8f, 0.1f, 0.0f, 14.0f, 0.0f, 0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);

    if (realtime_skirmish) {
        w->cfg.mode = MK_MODE_REALTIME;
        for (uint32_t i = 0u; i < 64u; ++i) {
            float rx, ry, vx, vy;
            uint8_t team;
            seed = seed * 1664525u + 1013904223u;
            rx = 11.5f + (float)((seed >> 8) % 160u) * 0.1f;
            seed = seed * 1664525u + 1013904223u;
            ry = 8.0f + (float)((seed >> 8) % 160u) * 0.1f;
            if (!(mk_get_tile(w, (int32_t)rx, (int32_t)ry) & MK_TILE_WALKABLE)) continue;
            seed = seed * 1664525u + 1013904223u;
            vx = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            seed = seed * 1664525u + 1013904223u;
            vy = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
            team = ((i % 5u) == 0u) ? MK_TEAM_PROJECTILE : MK_TEAM_ENEMY;
            mk_spawn_entity(w, rx, ry, mk_sample_ground_z(w, rx, ry),
                            team == MK_TEAM_PROJECTILE ? vx * 4.0f : vx,
                            team == MK_TEAM_PROJECTILE ? vy * 4.0f : vy,
                            0.0f, team == MK_TEAM_PROJECTILE ? 0.22f : 0.42f,
                            50.0f, 0.0f, team, 0u,
                            team == MK_TEAM_PROJECTILE ? MK_MESH_PROJECTILE : MK_MESH_ENEMY, 1u);
        }
    } else {
        w->cfg.mode = MK_MODE_TACTICAL;
        mk_tac_ui_tune_and_start(w, 0x1337u);
    }

    /* Atmospheric dusk tactical lights (+ automatic glowing tracer lights in mk_step_fused_soa) */
    mk_add_static_light(w, 14.5f, 12.6f, 1.8f,  9.0f, 1.00f, 0.62f, 0.24f, 4.2f); /* Warm crate lantern */
    mk_add_static_light(w, 25.5f, 13.5f, 3.2f, 10.5f, 0.22f, 0.85f, 1.00f, 4.8f); /* Cyan sniper deck beacon */
    mk_add_static_light(w, 18.5f, 19.2f, 2.8f,  9.5f, 1.00f, 0.45f, 0.18f, 3.8f); /* Amber bunker doorway lamp */
    mk_add_static_light(w, 11.4f, 14.0f, 2.2f,  7.5f, 0.95f, 0.22f, 0.22f, 3.2f); /* Red perimeter warning light */
    mk_add_static_light(w, 21.8f, 15.2f, 1.6f,  7.0f, 0.45f, 0.95f, 0.55f, 2.6f); /* Subtle green terminal glow */

    mk_cam_init_default(&w->cam, 18.0f, 15.0f, 0.35f, (float)WIN_W / (float)WIN_H);
    w->stats.dirty_tiles = w->map_tiles;
}

static void add_stress_48_lights(MK_World *w) {
    uint32_t seed = 0xDEADBEEFu;
    for (uint32_t i = w->static_light_count; i < 48u; ++i) {
        float lx, ly, lz, cr, cg, cb;
        seed = seed * 1664525u + 1013904223u; lx = 8.0f + (float)((seed >> 8) % 240u) * 0.1f;
        seed = seed * 1664525u + 1013904223u; ly = 7.0f + (float)((seed >> 8) % 200u) * 0.1f;
        lz = mk_sample_ground_z(w, lx, ly) + 1.6f + (float)(i & 3u) * 0.4f;
        seed = seed * 1664525u + 1013904223u; cr = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
        seed = seed * 1664525u + 1013904223u; cg = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
        seed = seed * 1664525u + 1013904223u; cb = 0.25f + (float)((seed >> 8) % 75u) * 0.01f;
        mk_add_static_light(w, lx, ly, lz, 8.5f, cr, cg, cb, 0.85f);
    }
}

static void build_bench48_scene(MK_World *w, int vw, int vh, float pitch_rad) {
    uint32_t seed = 0x517cc1b7u;
    build_compound_3d(w, 0);
    w->cfg.mode = MK_MODE_REALTIME;
    for (uint32_t i = 0u; i < 180u; ++i) {
        float rx, ry, vx, vy;
        uint8_t team;
        seed = seed * 1664525u + 1013904223u; rx = 11.5f + (float)((seed >> 8) % 160u) * 0.1f;
        seed = seed * 1664525u + 1013904223u; ry =  8.0f + (float)((seed >> 8) % 160u) * 0.1f;
        if (!(mk_get_tile(w, (int32_t)rx, (int32_t)ry) & MK_TILE_WALKABLE)) continue;
        seed = seed * 1664525u + 1013904223u; vx = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
        seed = seed * 1664525u + 1013904223u; vy = ((float)((seed >> 8) % 200u) / 100.0f - 1.0f) * 3.0f;
        team = ((i % 6u) == 0u) ? MK_TEAM_PROJECTILE : MK_TEAM_ENEMY;
        mk_spawn_entity(w, rx, ry, mk_sample_ground_z(w, rx, ry),
                        team == MK_TEAM_PROJECTILE ? vx * 4.0f : vx,
                        team == MK_TEAM_PROJECTILE ? vy * 4.0f : vy,
                        0.0f, team == MK_TEAM_PROJECTILE ? 0.22f : 0.42f,
                        50.0f, 0.0f, team, 0u,
                        team == MK_TEAM_PROJECTILE ? MK_MESH_PROJECTILE : MK_MESH_ENEMY, 1u);
    }
    add_stress_48_lights(w);
    mk_cam_init_default(&w->cam, 18.0f, 15.0f, 0.35f, (float)vw / (float)vh);
    w->cam.pitch = pitch_rad;
    w->cam.distance = 17.5f;
    mk_cam_update(&w->cam);
    w->stats.dirty_tiles = w->map_tiles;
}

static const char *profile_name(MK_GpuProfile p) {
    if (p == MK_PROFILE_GENERIC_FWD) return "generic";
    if (p == MK_PROFILE_MALI_G57)    return "mali_g57";
    if (p == MK_PROFILE_INTEL_UHD)   return "intel_uhd";
    if (p == MK_PROFILE_AMD_IGPU)    return "amd_igpu";
    return "auto";
}

static int parse_profile(const char *s, MK_GpuProfile *out) {
    if (!s || !out) return 0;
    if (strcmp(s, "auto") == 0)     { *out = MK_PROFILE_AUTO; return 1; }
    if (strcmp(s, "generic") == 0)  { *out = MK_PROFILE_GENERIC_FWD; return 1; }
    if (strcmp(s, "mali_g57") == 0) { *out = MK_PROFILE_MALI_G57; return 1; }
    if (strcmp(s, "intel_uhd") == 0){ *out = MK_PROFILE_INTEL_UHD; return 1; }
    if (strcmp(s, "amd_igpu") == 0) { *out = MK_PROFILE_AMD_IGPU; return 1; }
    return 0;
}

static void bench_orbit_dynamic_lights(MK_World *w, int frame) {
    uint32_t i, sn = w->static_light_count;
    if (sn >= w->light_count) return;
    for (i = sn; i < w->light_count; ++i) {
        float a = (float)frame * 0.17f + (float)(i - sn) * 0.5235988f;
        float rad = 1.2f + 0.15f * (float)(i - sn);
        w->lights[i].wx = 25.5f + cosf(a) * rad * 1.6f;
        w->lights[i].wy = 13.2f + sinf(a) * rad;
    }
}

static int run_headless(const char *shot_dir, int bench48, int live48, int mdi, int vw, int vh, float pitch_rad, int zpre, int top4, int shadows, int shd_high, int shd_inst, MK_GpuProfile req_profile) {
    EGLDisplay dpy;
    EGLConfig cfg;
    EGLContext ctx;
    EGLSurface surf = EGL_NO_SURFACE;
    EGLint num_cfg = 0;
    GLuint fbo = 0u, color_rb = 0u, depth_rb = 0u;
    int use_fbo = 0;
    const EGLint surfaceless_cfg_attr[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 24,
        EGL_NONE
    };
    const EGLint pbuf_cfg_attr[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 24,
        EGL_NONE
    };
    const EGLint pbuf_attr[] = { EGL_WIDTH, vw, EGL_HEIGHT, vh, EGL_NONE };
    const EGLint ctx_attr[]  = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };

    MK_Config wcfg = { 4096u, 40u, 40u, 20u, 20u, 2.0f, 4096u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&wcfg, 0);
    void *mem = malloc(req);
    MK_World w;
    MK_RenderCaps caps;
    MK_RenderStats rs;
    MK_Renderer *ren;
    char path[512];
    double t0, t1;

    dpy = eglGetPlatformDisplay(0x31DD, EGL_DEFAULT_DISPLAY, NULL);
    if (dpy != EGL_NO_DISPLAY && eglInitialize(dpy, NULL, NULL)) {
        use_fbo = 1;
    } else {
        dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, NULL, NULL)) {
            fprintf(stderr, "EGL init failed\n");
            free(mem);
            return 1;
        }
    }
    eglBindAPI(EGL_OPENGL_ES_API);
    if (!eglChooseConfig(dpy, use_fbo ? surfaceless_cfg_attr : pbuf_cfg_attr, &cfg, 1, &num_cfg) || num_cfg < 1) {
        if (!use_fbo) {
            fprintf(stderr, "EGL choose config failed\n");
            eglTerminate(dpy); free(mem);
            return 1;
        }
        cfg = (EGLConfig)0;
    }
    if (!use_fbo) {
        surf = eglCreatePbufferSurface(dpy, cfg, pbuf_attr);
        if (surf == EGL_NO_SURFACE) {
            fprintf(stderr, "EGL pbuffer surface failed\n");
            eglTerminate(dpy); free(mem);
            return 1;
        }
    }
    ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, surf, surf, ctx)) {
        fprintf(stderr, "EGL context failed (err=0x%x)\n", (unsigned)eglGetError());
        if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
        eglTerminate(dpy); free(mem);
        return 1;
    }

    if (use_fbo) {
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenRenderbuffers(1, &color_rb);
        glBindRenderbuffer(GL_RENDERBUFFER, color_rb);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, vw, vh);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color_rb);
        glGenRenderbuffers(1, &depth_rb);
        glBindRenderbuffer(GL_RENDERBUFFER, depth_rb);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, vw, vh);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            fprintf(stderr, "Offscreen FBO incomplete\n");
            return 1;
        }
    }

    if (!mem || !mk_world_init(&w, &wcfg, mem, req, 0)) {
        fprintf(stderr, "World init failed\n");
        return 1;
    }

    ren = mk_renderer_create(wcfg.max_instances, wcfg.map_w, wcfg.map_h, &caps);
    if (!ren) {
        fprintf(stderr, "Renderer create failed\n");
        return 1;
    }

    if (req_profile != MK_PROFILE_AUTO) {
        if (!mk_renderer_set_profile(ren, req_profile)) {
            fprintf(stderr, "Requested profile '%s' is not supported on this GLES3 context\n", profile_name(req_profile));
            mk_renderer_destroy(ren);
            if (use_fbo) { glDeleteRenderbuffers(1, &depth_rb); glDeleteRenderbuffers(1, &color_rb); glDeleteFramebuffers(1, &fbo); }
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(dpy, ctx);
            if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
            eglTerminate(dpy);
            free(mem);
            return 1;
        }
        caps.profile = mk_renderer_get_profile(ren);
    }

    printf("GLES3 Ready: %s | %s | fb_fetch=%d pls=%d pls_ready=%d aniso=%d | profile=%s\n",
           caps.renderer_str, caps.version_str, caps.has_fb_fetch, caps.has_pls, caps.pls_ready, caps.has_anisotropy,
           profile_name(mk_renderer_get_profile(ren)));

    if (top4) {
        mk_renderer_set_flags(ren, mk_renderer_get_flags(ren) | MK_RF_TOP4_LIGHTS);
    }
    if (shadows) {
        mk_renderer_set_flags(ren, mk_renderer_get_flags(ren) | MK_RF_SHADOWS);
    }
    if (shd_high) {
        mk_renderer_set_flags(ren, mk_renderer_get_flags(ren) | MK_RF_SHADOWS | MK_RF_SHADOWS_HIGH);
    }
    if (shd_inst) {
        mk_renderer_set_flags(ren, mk_renderer_get_flags(ren) | MK_RF_SHADOWS | MK_RF_SHADOWS_INST);
    }
    if (mdi) {
        mk_renderer_set_flags(ren, mk_renderer_get_flags(ren) | MK_RF_MULTI_DRAW);
    }

    if (bench48) {
        const int warmup = 6, frames = 40;
        double fwd_ms, amd_ms, intel_ms;
        build_bench48_scene(&w, vw, vh, pitch_rad);
        mk_step_fused_soa(&w, 1.0f / 60.0f);
        if (zpre >= 0) {
            mk_renderer_set_flags(ren, zpre ? MK_RF_DEPTH_PREPASS : MK_RF_NONE);
        }
        zpre = (mk_renderer_get_flags(ren) & MK_RF_DEPTH_PREPASS) ? 1 : 0;

        mk_renderer_set_path(ren, MK_PATH_FORWARD);
        for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        t0 = now_ms();
        for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        fwd_ms = (now_ms() - t0) / (double)frames;
        printf("GPU_BENCH FWD-48L  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | err=0x%x\n",
               vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
               fwd_ms, 1000.0 / fwd_ms, (unsigned)glGetError());

        mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
        for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        t0 = now_ms();
        for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        amd_ms = (now_ms() - t0) / (double)frames;
        printf("GPU_BENCH AMD+G8   | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
               vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
               amd_ms, 1000.0 / amd_ms, fwd_ms / amd_ms, (unsigned)glGetError());
        if (shot_dir && shot_dir[0] && caps.profile != MK_PROFILE_INTEL_UHD) {
            snprintf(path, sizeof(path), "%s/bench_amd_g8.ppm", shot_dir);
            mk_renderer_read_ppm(vw, vh, path);
        }

        if (mk_renderer_set_path(ren, MK_PATH_INTEL_UHD)) {
            for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            intel_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH INTEL+G8 | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   intel_ms, 1000.0 / intel_ms, fwd_ms / intel_ms, (unsigned)glGetError());
            if (shot_dir && shot_dir[0] && caps.profile == MK_PROFILE_INTEL_UHD) {
                snprintf(path, sizeof(path), "%s/bench_intel_g8.ppm", shot_dir);
                mk_renderer_read_ppm(vw, vh, path);
            }
        }

        /* Explicit Top-4 (G4) quality tier comparison (never conflated with official Top-8 G8!) */
        mk_renderer_set_flags(ren, (zpre ? MK_RF_DEPTH_PREPASS : 0u) | MK_RF_TOP4_LIGHTS);
        mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
        for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        t0 = now_ms();
        for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        amd_ms = (now_ms() - t0) / (double)frames;
        printf("GPU_BENCH AMD+G4   | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
               vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
               amd_ms, 1000.0 / amd_ms, fwd_ms / amd_ms, (unsigned)glGetError());
        if (shot_dir && shot_dir[0] && caps.profile != MK_PROFILE_INTEL_UHD) {
            snprintf(path, sizeof(path), "%s/bench_amd_g4.ppm", shot_dir);
            mk_renderer_read_ppm(vw, vh, path);
        }

        if (mk_renderer_set_path(ren, MK_PATH_INTEL_UHD)) {
            for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            intel_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH INTEL+G4 | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   intel_ms, 1000.0 / intel_ms, fwd_ms / intel_ms, (unsigned)glGetError());
            if (shot_dir && shot_dir[0] && caps.profile == MK_PROFILE_INTEL_UHD) {
                snprintf(path, sizeof(path), "%s/bench_intel_g4.ppm", shot_dir);
                mk_renderer_read_ppm(vw, vh, path);
            }
        }
        mk_renderer_set_flags(ren, zpre ? MK_RF_DEPTH_PREPASS : MK_RF_NONE);

        /* Explicit G8 + Directional Sun Shadow Map comparison (dirty-checked 512x512 D16 PCF) */
        mk_renderer_set_flags(ren, (zpre ? MK_RF_DEPTH_PREPASS : 0u) | MK_RF_SHADOWS);
        mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
        for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        t0 = now_ms();
        for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
        amd_ms = (now_ms() - t0) / (double)frames;
        printf("GPU_BENCH AMD+SHD  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
               vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
               amd_ms, 1000.0 / amd_ms, fwd_ms / amd_ms, (unsigned)glGetError());
        if (shot_dir && shot_dir[0] && caps.profile != MK_PROFILE_INTEL_UHD) {
            snprintf(path, sizeof(path), "%s/bench_amd_shd.ppm", shot_dir);
            mk_renderer_read_ppm(vw, vh, path);
        }
        if (mk_renderer_set_path(ren, MK_PATH_INTEL_UHD)) {
            for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            intel_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH INTL+SHD | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   intel_ms, 1000.0 / intel_ms, fwd_ms / intel_ms, (unsigned)glGetError());
        }
        if (shd_high || shd_inst) {
            uint32_t base_f = (zpre ? MK_RF_DEPTH_PREPASS : 0u) | MK_RF_SHADOWS;
            const struct { const char *lbl; uint32_t add; } cases[3] = {
                { "AMD+SHDI  ", MK_RF_SHADOWS_INST },
                { "AMD+SHD1K ", MK_RF_SHADOWS_HIGH },
                { "AMD+SHD1KI", MK_RF_SHADOWS_HIGH | MK_RF_SHADOWS_INST }
            };
            mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
            for (int c = 0; c < 3; ++c) {
                if ((c == 0 && !shd_inst) || (c == 1 && !shd_high) || (c == 2 && !(shd_high && shd_inst))) continue;
                mk_renderer_set_flags(ren, base_f | cases[c].add);
                for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                t0 = now_ms();
                for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                amd_ms = (now_ms() - t0) / (double)frames;
                printf("GPU_BENCH %s | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
                       cases[c].lbl, vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                       amd_ms, 1000.0 / amd_ms, fwd_ms / amd_ms, (unsigned)glGetError());
                if (c == 2 && shot_dir && shot_dir[0]) {
                    snprintf(path, sizeof(path), "%s/bench_amd_shd1ki.ppm", shot_dir);
                    mk_renderer_read_ppm(vw, vh, path);
                }
            }
        }
        if (req_profile == MK_PROFILE_MALI_G57 && mk_renderer_set_path(ren, MK_PATH_MALI_FPK)) {
            for (int i = 0; i < warmup; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            amd_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH MALI+G8  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | speedup=%.2fx | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   amd_ms, 1000.0 / amd_ms, fwd_ms / amd_ms, (unsigned)glGetError());
        }
        if (live48) {
            /* Live dynamic-light churn: 48 fixed static lights + 12 orbiting dynamic lights.
             * Exercises the cached static light-grid base + incremental dynamic merge. */
            mk_renderer_set_flags(ren, (zpre ? MK_RF_DEPTH_PREPASS : 0u) | (top4 ? MK_RF_TOP4_LIGHTS : 0u));
            mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
            for (int i = 0; i < warmup; ++i) { bench_orbit_dynamic_lights(&w, i); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { bench_orbit_dynamic_lights(&w, i + warmup); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            amd_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH LIVE+G8  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   amd_ms, 1000.0 / amd_ms, (unsigned)glGetError());
            if (mk_renderer_set_path(ren, MK_PATH_INTEL_UHD)) {
                for (int i = 0; i < warmup; ++i) { bench_orbit_dynamic_lights(&w, i); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                t0 = now_ms();
                for (int i = 0; i < frames; ++i) { bench_orbit_dynamic_lights(&w, i + warmup); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                intel_ms = (now_ms() - t0) / (double)frames;
                printf("GPU_BENCH LIVI+G8  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | err=0x%x\n",
                       vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                       intel_ms, 1000.0 / intel_ms, (unsigned)glGetError());
            }
            mk_renderer_set_flags(ren, (zpre ? MK_RF_DEPTH_PREPASS : 0u) | MK_RF_TOP4_LIGHTS);
            mk_renderer_set_path(ren, MK_PATH_FWD_CLUSTERED);
            for (int i = 0; i < warmup; ++i) { bench_orbit_dynamic_lights(&w, i); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            t0 = now_ms();
            for (int i = 0; i < frames; ++i) { bench_orbit_dynamic_lights(&w, i + warmup); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
            amd_ms = (now_ms() - t0) / (double)frames;
            printf("GPU_BENCH LIVE+G4  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | err=0x%x\n",
                   vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                   amd_ms, 1000.0 / amd_ms, (unsigned)glGetError());
            if (mk_renderer_set_path(ren, MK_PATH_INTEL_UHD)) {
                for (int i = 0; i < warmup; ++i) { bench_orbit_dynamic_lights(&w, i); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                t0 = now_ms();
                for (int i = 0; i < frames; ++i) { bench_orbit_dynamic_lights(&w, i + warmup); mk_renderer_render(ren, &w, vw, vh, &rs); glFinish(); }
                intel_ms = (now_ms() - t0) / (double)frames;
                printf("GPU_BENCH LIVI+G4  | %dx%d p=%.2f zpre=%d | lights=%u inst=%u markers=%u draws=%u up=%u | %.3f ms/frame (%.1f fps) | err=0x%x\n",
                       vw, vh, pitch_rad, zpre, rs.lights_used, rs.instances_drawn, rs.marker_instances, rs.draw_calls, rs.tex_uploads,
                       intel_ms, 1000.0 / intel_ms, (unsigned)glGetError());
            }
        }
        mk_renderer_set_flags(ren, zpre ? MK_RF_DEPTH_PREPASS : MK_RF_NONE);
    } else {
        build_compound_3d(&w, 0);
        mk_step_fused_soa(&w, 1.0f / 60.0f);
        t0 = now_ms();
        mk_renderer_render(ren, &w, vw, vh, &rs);
        glFinish();
        t1 = now_ms();
        snprintf(path, sizeof(path), "%s/shot_0_yaw45.ppm", shot_dir);
        mk_renderer_read_ppm(vw, vh, path);
        printf("[shot 0] yaw=45deg pitch=46deg | %.2f ms | draws=%u tris=%u inst=%u markers=%u rebuilds=%u vis=%u/%u\n",
               t1 - t0, rs.draw_calls, rs.terrain_tris, rs.instances_drawn, rs.marker_instances,
               rs.terrain_rebuilds, w.stats.visible_entities, w.stats.active_count);

        mk_cam_orbit(&w.cam, 2.01f, -0.08f);
        mk_step_fused_soa(&w, 1.0f / 60.0f);
        t0 = now_ms();
        mk_renderer_render(ren, &w, vw, vh, &rs);
        glFinish();
        t1 = now_ms();
        snprintf(path, sizeof(path), "%s/shot_1_yaw160.ppm", shot_dir);
        mk_renderer_read_ppm(vw, vh, path);
        printf("[shot 1] yaw=160deg pitch=41deg | %.2f ms | draws=%u tris=%u inst=%u markers=%u rebuilds=%u\n",
               t1 - t0, rs.draw_calls, rs.terrain_tris, rs.instances_drawn, rs.marker_instances, rs.terrain_rebuilds);

        w.cam.target[0] = 17.5f; w.cam.target[1] = 14.0f; w.cam.target[2] = 0.6f;
        w.cam.yaw = -0.95f; w.cam.pitch = 0.44f; w.cam.distance = 13.5f;
        mk_cam_update(&w.cam);
        mk_step_fused_soa(&w, 1.0f / 60.0f);
        mk_renderer_render(ren, &w, vw, vh, &rs);
        snprintf(path, sizeof(path), "%s/shot_2_lowpitch.ppm", shot_dir);
        mk_renderer_read_ppm(vw, vh, path);
        printf("[shot 2] yaw=-54deg pitch=25deg zoom=13.5 | draws=%u inst=%u markers=%u rebuilds=%u\n",
               rs.draw_calls, rs.instances_drawn, rs.marker_instances, rs.terrain_rebuilds);

        build_compound_3d(&w, 1);
        for (int t = 0; t < 20; ++t) mk_step_fused_soa(&w, 1.0f / 60.0f);
        w.cam.yaw = 0.25f; w.cam.pitch = 0.72f; w.cam.distance = 23.0f;
        mk_cam_update(&w.cam);
        mk_renderer_render(ren, &w, vw, vh, &rs);
        snprintf(path, sizeof(path), "%s/shot_3_realtime.ppm", shot_dir);
        mk_renderer_read_ppm(vw, vh, path);
        printf("[shot 3] realtime skirmish | draws=%u inst=%u markers=%u active=%u events=%u err=0x%x\n",
               rs.draw_calls, rs.instances_drawn, rs.marker_instances, w.stats.active_count,
               w.stats.events_emitted, (unsigned)glGetError());

        {
            float hit[3];
            if (mk_cam_pick_ground(&w.cam, 0.0f, 0.0f, w.cam.target[2], hit)) {
                printf("Pick check (center NDC -> ground z=%.2f): (%.2f, %.2f, %.2f) vs target (%.2f, %.2f, %.2f)\n",
                       w.cam.target[2], hit[0], hit[1], hit[2], w.cam.target[0], w.cam.target[1], w.cam.target[2]);
            }
        }
    }

    mk_renderer_destroy(ren);
    if (use_fbo) {
        glDeleteRenderbuffers(1, &depth_rb);
        glDeleteRenderbuffers(1, &color_rb);
        glDeleteFramebuffers(1, &fbo);
    }
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
    eglTerminate(dpy);
    free(mem);
    return 0;
}

static int run_x11(MK_GpuProfile req_profile) {
    Display *xdpy = XOpenDisplay(NULL);
    Window root, win;
    XSetWindowAttributes swa;
    Atom wm_delete;
    EGLDisplay edpy;
    EGLConfig ecfg;
    EGLContext ectx;
    EGLSurface esurf;
    EGLint num_cfg = 0;
    const EGLint cfg_attr[] = {
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 24,
        EGL_NONE
    };
    const EGLint ctx_attr[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };

    MK_Config wcfg = { 4096u, 40u, 40u, 20u, 20u, 2.0f, 4096u, MK_MODE_TACTICAL };
    size_t req = mk_required_bytes(&wcfg, 0);
    void *mem = malloc(req);
    MK_World w;
    MK_RenderCaps caps;
    MK_Renderer *ren;
    int running = 1, cur_w = WIN_W, cur_h = WIN_H;
    int keys[8] = {0}; /* W,S,A,D,Q,E,R,F */
    int drag_rot = 0, last_mx = 0, last_my = 0;
    float pick_target[3] = { 18.0f, 15.0f, 0.0f };
    uint32_t tac_target = UINT32_MAX;
    int32_t tac_goal_x = -1, tac_goal_y = -1;
    MK_Instance tac_ov[128];
    char tac_msg[160] = "";
    char title_buf[256];
    double prev_t;

    if (!xdpy) {
        fprintf(stderr, "No X11 DISPLAY available. Run with --headless --shots <dir>\n");
        free(mem);
        return 1;
    }

    root = DefaultRootWindow(xdpy);
    swa.event_mask = ExposureMask | KeyPressMask | KeyReleaseMask | ButtonPressMask |
                     ButtonReleaseMask | PointerMotionMask | StructureNotifyMask;
    win = XCreateWindow(xdpy, root, 0, 0, WIN_W, WIN_H, 0, CopyFromParent, InputOutput,
                        CopyFromParent, CWEventMask, &swa);
    XStoreName(xdpy, win, "Monokernel 3D — Click move/attack | Enter end turn | K reset | WASD/QE/RF | Tab mode");
    wm_delete = XInternAtom(xdpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(xdpy, win, &wm_delete, 1);
    XMapWindow(xdpy, win);

    edpy = eglGetDisplay((EGLNativeDisplayType)xdpy);
    eglInitialize(edpy, NULL, NULL);
    eglBindAPI(EGL_OPENGL_ES_API);
    eglChooseConfig(edpy, cfg_attr, &ecfg, 1, &num_cfg);
    esurf = eglCreateWindowSurface(edpy, ecfg, (EGLNativeWindowType)win, NULL);
    ectx  = eglCreateContext(edpy, ecfg, EGL_NO_CONTEXT, ctx_attr);
    eglMakeCurrent(edpy, esurf, esurf, ectx);
    eglSwapInterval(edpy, 1);

    mk_world_init(&w, &wcfg, mem, req, 0);
    build_compound_3d(&w, 0);
    ren = mk_renderer_create(wcfg.max_instances, wcfg.map_w, wcfg.map_h, &caps);
    if (req_profile != MK_PROFILE_AUTO && !mk_renderer_set_profile(ren, req_profile)) {
        fprintf(stderr, "Requested profile '%s' is not supported on this GLES3 context\n", profile_name(req_profile));
        mk_renderer_destroy(ren);
        eglMakeCurrent(edpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(edpy, ectx);
        eglDestroySurface(edpy, esurf);
        eglTerminate(edpy);
        XDestroyWindow(xdpy, win);
        XCloseDisplay(xdpy);
        free(mem);
        return 1;
    }
    {
        uint32_t ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                tac_ov, 128u, tac_msg, sizeof(tac_msg));
        mk_renderer_set_overlay(ren, tac_ov, ov_n);
        snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset Tab=Action", tac_msg);
        XStoreName(xdpy, win, title_buf);
    }
    printf("Interactive X11 GLES3: %s | %s | profile=%s\n",
           caps.renderer_str, caps.version_str, profile_name(mk_renderer_get_profile(ren)));

    prev_t = now_ms();
    while (running) {
        double now, dt;
        while (XPending(xdpy) > 0) {
            XEvent ev;
            XNextEvent(xdpy, &ev);
            if (ev.type == ClientMessage && (Atom)ev.xclient.data.l[0] == wm_delete) running = 0;
            else if (ev.type == ConfigureNotify) {
                cur_w = ev.xconfigure.width > 1 ? ev.xconfigure.width : 1;
                cur_h = ev.xconfigure.height > 1 ? ev.xconfigure.height : 1;
                w.cam.aspect = (float)cur_w / (float)cur_h;
                mk_cam_update(&w.cam);
            } else if (ev.type == KeyPress || ev.type == KeyRelease) {
                int down = (ev.type == KeyPress);
                KeySym ks = XLookupKeysym(&ev.xkey, 0);
                if (ks == XK_Escape && down) running = 0;
                else if (ks == XK_w) keys[0] = down;
                else if (ks == XK_s) keys[1] = down;
                else if (ks == XK_a) keys[2] = down;
                else if (ks == XK_d) keys[3] = down;
                else if (ks == XK_q) keys[4] = down;
                else if (ks == XK_e) keys[5] = down;
                else if (ks == XK_r) keys[6] = down;
                else if (ks == XK_f) keys[7] = down;
                else if (down && (ks == XK_plus || ks == XK_equal)) mk_cam_zoom(&w.cam, 0.88f);
                else if (down && ks == XK_minus) mk_cam_zoom(&w.cam, 1.14f);
                else if (down && (ks == XK_Tab || ks == XK_m)) {
                    int next_rt = (w.cfg.mode == MK_MODE_TACTICAL) ? 1 : 0;
                    build_compound_3d(&w, next_rt);
                    tac_target = UINT32_MAX; tac_goal_x = -1; tac_goal_y = -1;
                    if (next_rt) {
                        mk_renderer_set_overlay(ren, NULL, 0u);
                        XStoreName(xdpy, win, "Monokernel 3D [ACTION] WASD/QE/RF | Click move | Space fire | Tab=Tactical");
                    } else {
                        uint32_t ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                                tac_ov, 128u, tac_msg, sizeof(tac_msg));
                        mk_renderer_set_overlay(ren, tac_ov, ov_n);
                        snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset Tab=Action", tac_msg);
                        XStoreName(xdpy, win, title_buf);
                    }
                } else if (down && w.cfg.mode == MK_MODE_TACTICAL && (ks == XK_Return || ks == XK_n)) {
                    tac_target = UINT32_MAX; tac_goal_x = -1; tac_goal_y = -1;
                    mk_tac_ui_end_turn_and_ai(&w, tac_msg, sizeof(tac_msg));
                    {
                        uint32_t ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                                tac_ov, 128u, NULL, 0u);
                        mk_renderer_set_overlay(ren, tac_ov, ov_n);
                        snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset", tac_msg);
                        XStoreName(xdpy, win, title_buf);
                    }
                } else if (down && w.cfg.mode == MK_MODE_TACTICAL && (ks == XK_k || ks == XK_BackSpace)) {
                    build_compound_3d(&w, 0);
                    tac_target = UINT32_MAX; tac_goal_x = -1; tac_goal_y = -1;
                    {
                        uint32_t ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                                tac_ov, 128u, tac_msg, sizeof(tac_msg));
                        mk_renderer_set_overlay(ren, tac_ov, ov_n);
                        snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset", tac_msg);
                        XStoreName(xdpy, win, title_buf);
                    }
                } else if (down && ks == XK_space) {
                    float dx = pick_target[0] - w.px[0], dy = pick_target[1] - w.py[0];
                    float dl = sqrtf(dx * dx + dy * dy);
                    if (dl > 0.1f) {
                        mk_spawn_entity(&w, w.px[0], w.py[0], w.pz[0] + 0.1f,
                                        (dx / dl) * 18.0f, (dy / dl) * 18.0f, 0.0f,
                                        0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
                    }
                }
            } else if (ev.type == ButtonPress) {
                if (ev.xbutton.button == Button3) {
                    drag_rot = 1; last_mx = ev.xbutton.x; last_my = ev.xbutton.y;
                } else if (ev.xbutton.button == Button4) {
                    mk_cam_zoom(&w.cam, 0.90f);
                } else if (ev.xbutton.button == Button5) {
                    mk_cam_zoom(&w.cam, 1.11f);
                } else if (ev.xbutton.button == Button1) {
                    float nx = (2.0f * (float)ev.xbutton.x) / (float)cur_w - 1.0f;
                    float ny = 1.0f - (2.0f * (float)ev.xbutton.y) / (float)cur_h;
                    if (w.cfg.mode == MK_MODE_TACTICAL) {
                        if (mk_tac_ui_pick_world(&w, nx, ny, pick_target)) {
                            uint32_t act = mk_tactical_active_unit(&w);
                            uint32_t enemy = mk_tac_ui_find_enemy(&w, pick_target[0], pick_target[1], 0.95f);
                            if (act != UINT32_MAX && w.team[act] == MK_TEAM_SQUAD && enemy != UINT32_MAX) {
                                int res = mk_tactical_attack(&w, act, enemy);
                                if (res != 0) {
                                    mk_tac_ui_spawn_tracer(&w, act, enemy);
                                    snprintf(tac_msg, sizeof(tac_msg), "R%u U%u -> E%u %s (AP%.1f)",
                                             w.tactical.round_index, act, enemy,
                                             res == 2 ? "KILL!" : (res == 1 ? "HIT" : "MISS"), w.cold[act].ap);
                                    tac_target = (res == 2) ? UINT32_MAX : enemy;
                                } else {
                                    snprintf(tac_msg, sizeof(tac_msg), "R%u U%u: cannot fire at E%u", w.tactical.round_index, act, enemy);
                                    tac_target = enemy;
                                }
                            } else if (act != UINT32_MAX && w.team[act] == MK_TEAM_SQUAD) {
                                int32_t gx = (int32_t)pick_target[0], gy = (int32_t)pick_target[1];
                                if (mk_tactical_move(&w, act, gx, gy)) {
                                    tac_target = UINT32_MAX; tac_goal_x = -1; tac_goal_y = -1;
                                    snprintf(tac_msg, sizeof(tac_msg), "R%u U%u moved (%d,%d) AP%.1f",
                                             w.tactical.round_index, act, gx, gy, w.cold[act].ap);
                                }
                            }
                            {
                                uint32_t ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                                        tac_ov, 128u, NULL, 0u);
                                mk_renderer_set_overlay(ren, tac_ov, ov_n);
                                if (w.tactical.winner_team == MK_TEAM_SQUAD) {
                                    snprintf(tac_msg, sizeof(tac_msg), "VICTORY in R%u! Press K to reset", w.tactical.round_index);
                                } else if (w.tactical.winner_team == MK_TEAM_ENEMY) {
                                    snprintf(tac_msg, sizeof(tac_msg), "DEFEAT in R%u! Press K to reset", w.tactical.round_index);
                                }
                                snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset", tac_msg);
                                XStoreName(xdpy, win, title_buf);
                            }
                        }
                    } else if (mk_cam_pick_ground(&w.cam, nx, ny, 0.0f, pick_target)) {
                        if (mk_get_tile(&w, (int32_t)pick_target[0], (int32_t)pick_target[1]) & MK_TILE_WALKABLE) {
                            w.yaw[0] = atan2f(pick_target[1] - w.py[0], pick_target[0] - w.px[0]);
                            w.px[0]  = pick_target[0];
                            w.py[0]  = pick_target[1];
                            w.pz[0]  = mk_sample_ground_z(&w, w.px[0], w.py[0]);
                        }
                    }
                }
            } else if (ev.type == ButtonRelease && ev.xbutton.button == Button3) {
                drag_rot = 0;
            } else if (ev.type == MotionNotify) {
                if (drag_rot) {
                    int dx = ev.xmotion.x - last_mx;
                    int dy = ev.xmotion.y - last_my;
                    last_mx = ev.xmotion.x; last_my = ev.xmotion.y;
                    mk_cam_orbit(&w.cam, -(float)dx * 0.008f, (float)dy * 0.006f);
                } else if (w.cfg.mode == MK_MODE_TACTICAL && w.tactical.winner_team == 0u) {
                    float nx = (2.0f * (float)ev.xmotion.x) / (float)cur_w - 1.0f;
                    float ny = 1.0f - (2.0f * (float)ev.xmotion.y) / (float)cur_h;
                    float hp[3];
                    if (mk_tac_ui_pick_world(&w, nx, ny, hp)) {
                        uint32_t enemy = mk_tac_ui_find_enemy(&w, hp[0], hp[1], 0.95f);
                        int32_t gx = (enemy == UINT32_MAX) ? (int32_t)hp[0] : -1;
                        int32_t gy = (enemy == UINT32_MAX) ? (int32_t)hp[1] : -1;
                        if (enemy != tac_target || gx != tac_goal_x || gy != tac_goal_y) {
                            uint32_t ov_n;
                            tac_target = enemy;
                            tac_goal_x = gx;
                            tac_goal_y = gy;
                            ov_n = mk_tac_ui_build_overlay(&w, tac_target, tac_goal_x, tac_goal_y,
                                                           tac_ov, 128u, tac_msg, sizeof(tac_msg));
                            mk_renderer_set_overlay(ren, tac_ov, ov_n);
                            snprintf(title_buf, sizeof(title_buf), "Monokernel 3D [TACT] %s | Enter=EndTurn K=Reset", tac_msg);
                            XStoreName(xdpy, win, title_buf);
                        }
                    }
                }
            }
        }

        now = now_ms();
        dt = (now - prev_t) * 0.001;
        prev_t = now;
        if (dt > 0.05) dt = 0.05;

        {
            float pan = (float)dt * 12.0f;
            float rot = (float)dt * 1.9f;
            float tilt = (float)dt * 1.1f;
            if (keys[0] || keys[1] || keys[2] || keys[3]) {
                mk_cam_pan_local(&w.cam, (float)(keys[3] - keys[2]) * pan,
                                 (float)(keys[0] - keys[1]) * pan, (float)w.cfg.map_w, (float)w.cfg.map_h);
            }
            if (keys[4] || keys[5] || keys[6] || keys[7]) {
                mk_cam_orbit(&w.cam, (float)(keys[5] - keys[4]) * rot, (float)(keys[6] - keys[7]) * tilt);
            }
        }

        mk_step_fused_soa(&w, (float)dt);
        mk_renderer_render(ren, &w, cur_w, cur_h, NULL);
        eglSwapBuffers(edpy, esurf);
    }

    mk_renderer_destroy(ren);
    eglMakeCurrent(edpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(edpy, ectx);
    eglDestroySurface(edpy, esurf);
    eglTerminate(edpy);
    XDestroyWindow(xdpy, win);
    XCloseDisplay(xdpy);
    free(mem);
    return 0;
}

int main(int argc, char **argv) {
    int headless = 0, bench48 = 0, live48 = 0, mdi = 0, zpre = -1, top4 = 0, shadows = 0, shd_high = 0, shd_inst = 0;
    MK_GpuProfile req_profile = MK_PROFILE_AUTO;
    int vw = WIN_W, vh = WIN_H;
    float pitch_rad = 0.42f;
    const char *shots = "build";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--headless") == 0) headless = 1;
        else if (strcmp(argv[i], "--bench48") == 0) { headless = 1; bench48 = 1; }
        else if (strcmp(argv[i], "--bench48-live") == 0) { headless = 1; bench48 = 1; live48 = 1; }
        else if (strcmp(argv[i], "--mdi") == 0) mdi = 1;
        else if (strcmp(argv[i], "--zpre") == 0) zpre = 1;
        else if (strcmp(argv[i], "--no-zpre") == 0) zpre = 0;
        else if (strcmp(argv[i], "--top4") == 0) top4 = 1;
        else if (strcmp(argv[i], "--shadows") == 0) shadows = 1;
        else if (strcmp(argv[i], "--shadows-high") == 0) { shadows = 1; shd_high = 1; }
        else if (strcmp(argv[i], "--shadows-inst") == 0) { shadows = 1; shd_inst = 1; }
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            if (!parse_profile(argv[++i], &req_profile)) {
                fprintf(stderr, "Unknown --profile '%s' (valid: auto|generic|mali_g57|intel_uhd|amd_igpu)\n", argv[i]);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--pitch") == 0 && i + 1 < argc) {
            pitch_rad = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--shots") == 0 && i + 1 < argc) shots = argv[++i];
        else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            int tw = 0, th = 0;
            if (sscanf(argv[++i], "%dx%d", &tw, &th) == 2 && tw > 64 && th > 64) { vw = tw; vh = th; }
        }
    }
    return headless ? run_headless(shots, bench48, live48, mdi, vw, vh, pitch_rad, zpre, top4, shadows, shd_high, shd_inst, req_profile)
                    : run_x11(req_profile);
}
