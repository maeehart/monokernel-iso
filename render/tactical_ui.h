#ifndef TACTICAL_UI_H
#define TACTICAL_UI_H

/*
 * Shared tactical UI helpers for X11 (platform_app.c) and Android (android_bridge.c).
 * Uses MK_MESH_MARKER instances via mk_renderer_set_overlay() — zero extra draw calls
 * and zero runtime overhead when tactical overlays are cleared.
 */

#include "monokernel.h"
#include "renderer_gles3.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static inline void mk_tac_ui_add_marker(MK_Instance *out, uint32_t *cnt, uint32_t max_out,
                                        float wx, float wy, float ground_z, float hover_z,
                                        float scale, uint32_t rgba_abgr, uint32_t id_tag) {
    MK_Instance *m;
    if (*cnt >= max_out) return;
    m = &out[(*cnt)++];
    m->wx         = wx;
    m->wy         = wy;
    /* MK_MESH_MARKER octahedron local center sits at Z = 1.88. */
    m->wz         = ground_z + hover_z - 1.88f * scale;
    m->scale      = scale;
    m->yaw_u16    = 0u;
    m->mesh_id    = MK_MESH_MARKER;
    m->flags_team = 0u;
    m->height_q8  = 256u;
    m->rgba_tint  = rgba_abgr;
    m->entity_id  = id_tag;
}

static inline void mk_tac_ui_tune_and_start(MK_World *w, uint32_t seed) {
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        if (w->team[i] == MK_TEAM_SQUAD) {
            int is_sniper = (i == 2u);
            w->cold[i].damage       = is_sniper ? 26.0f : 20.0f;
            w->cold[i].weapon_range = is_sniper ? 14.0f : 11.0f;
            w->cold[i].max_ap       = 10.0f;
        } else if (w->team[i] == MK_TEAM_ENEMY) {
            w->cold[i].damage       = 14.0f;
            w->cold[i].weapon_range = 10.0f;
            w->cold[i].max_ap       = 8.0f;
        }
    }
    mk_tactical_start(w, seed);
}

static inline int mk_tac_ui_pick_world(const MK_World *w, float nx, float ny, float out_xyz[3]) {
    float deck[3];
    if (mk_cam_pick_ground(&w->cam, nx, ny, 1.35f, deck)) {
        if (mk_sample_ground_z(w, deck[0], deck[1]) > 0.7f) {
            out_xyz[0] = deck[0];
            out_xyz[1] = deck[1];
            out_xyz[2] = deck[2];
            return 1;
        }
    }
    if (mk_cam_pick_ground(&w->cam, nx, ny, 0.0f, out_xyz)) {
        out_xyz[2] = mk_sample_ground_z(w, out_xyz[0], out_xyz[1]);
        return 1;
    }
    return 0;
}

static inline uint32_t mk_tac_ui_find_enemy(const MK_World *w, float wx, float wy, float max_dist) {
    uint32_t best = UINT32_MAX;
    float best_d2 = max_dist * max_dist;
    for (uint32_t i = 0u; i < w->entity_count; ++i) {
        float dx, dy, d2;
        if (w->team[i] != MK_TEAM_ENEMY || !(w->flags[i] & MK_ENT_ALIVE)) continue;
        dx = w->px[i] - wx;
        dy = w->py[i] - wy;
        d2 = dx * dx + dy * dy;
        if (d2 <= best_d2) {
            best_d2 = d2;
            best = i;
        }
    }
    return best;
}

static inline const char *mk_tac_ui_cover_tag(const MK_ShotPreview *pv) {
    if (pv->flanked) return "FLANK";
    if (pv->cover_tier == 2) return "HIGH";
    if (pv->cover_tier == 1) return "LOW";
    return "OPEN";
}

static inline uint32_t mk_tac_ui_build_overlay(
    MK_World *w,
    uint32_t target_enemy,
    int32_t goal_tx, int32_t goal_ty,
    MK_Instance *out, uint32_t max_out,
    char *out_msg, size_t msg_sz
) {
    uint32_t cnt = 0u;
    uint32_t act = mk_tactical_active_unit(w);
    if (!w->tactical.active || w->tactical.winner_team != 0u) {
        if (out_msg && msg_sz > 0u) {
            if (w->tactical.winner_team == MK_TEAM_SQUAD) snprintf(out_msg, msg_sz, "VICTORY! Reset to replay");
            else if (w->tactical.winner_team == MK_TEAM_ENEMY) snprintf(out_msg, msg_sz, "DEFEAT! Reset to replay");
            else out_msg[0] = '\0';
        }
        return 0u;
    }
    if (act == UINT32_MAX || !(w->flags[act] & MK_ENT_ALIVE)) return 0u;

    /* Active unit beacon (gold diamond above unit) */
    mk_tac_ui_add_marker(out, &cnt, max_out, w->px[act], w->py[act], w->pz[act],
                         2.40f, 1.15f, 0xFF3AD8FFu, 0xFFFF0001u);

    if (target_enemy != UINT32_MAX && target_enemy < w->entity_count &&
        w->team[target_enemy] == MK_TEAM_ENEMY && (w->flags[target_enemy] & MK_ENT_ALIVE)) {
        MK_ShotPreview pv;
        memset(&pv, 0, sizeof(pv));
        mk_tac_ui_add_marker(out, &cnt, max_out,
                             w->px[target_enemy], w->py[target_enemy], w->pz[target_enemy],
                             2.28f, 1.25f, 0xFF3C44FFu, 0xFFFF0002u);
        if (mk_calc_shot_preview(w, act, target_enemy, &pv) && out_msg && msg_sz > 0u) {
            const char *hg = (pv.high_ground > 0) ? " +HG" : ((pv.high_ground < 0) ? " -HG" : "");
            snprintf(out_msg, msg_sz, "R%u U%u AP%.1f | E%u %.0f%% %.0fdmg %s%s",
                     w->tactical.round_index, act, w->cold[act].ap, target_enemy,
                     pv.hit_chance * 100.0f, pv.expected_dmg, mk_tac_ui_cover_tag(&pv), hg);
        } else if (out_msg && msg_sz > 0u) {
            snprintf(out_msg, msg_sz, "R%u U%u AP%.1f | E%u %s",
                     w->tactical.round_index, act, w->cold[act].ap, target_enemy,
                     !pv.has_los ? "NO LOS" : (!pv.in_range ? "OUT OF RANGE" : "INVALID"));
        }
        return cnt;
    }

    if (goal_tx >= 0 && goal_ty >= 0 &&
        (uint32_t)goal_tx < w->cfg.map_w && (uint32_t)goal_ty < w->cfg.map_h) {
        int32_t path_xy[128];
        float cost = 0.0f;
        uint32_t steps = mk_find_path(w, (int32_t)w->px[act], (int32_t)w->py[act],
                                      goal_tx, goal_ty, path_xy, 64u, &cost);
        if (steps > 0u) {
            int can_afford = (cost <= w->cold[act].ap + 1e-4f);
            uint32_t col_step = can_afford ? 0xFFFFE638u : 0xFF3888FFu;
            uint32_t col_goal = can_afford ? 0xFF60F560u : 0xFF3C58FFu;
            for (uint32_t i = 0u; i < steps; ++i) {
                float tx = (float)path_xy[i * 2u] + 0.5f;
                float ty = (float)path_xy[i * 2u + 1u] + 0.5f;
                float gz = mk_sample_ground_z(w, tx, ty);
                int is_last = (i + 1u == steps);
                mk_tac_ui_add_marker(out, &cnt, max_out, tx, ty, gz,
                                     is_last ? 0.52f : 0.34f,
                                     is_last ? 0.92f : 0.58f,
                                     is_last ? col_goal : col_step,
                                     0xFFFF0100u + i);
            }
            if (out_msg && msg_sz > 0u) {
                snprintf(out_msg, msg_sz, "R%u U%u AP%.1f | PATH %ut %.1fAP%s",
                         w->tactical.round_index, act, w->cold[act].ap,
                         steps, cost, can_afford ? "" : " (LOW AP)");
            }
            return cnt;
        }
    }

    if (out_msg && msg_sz > 0u) {
        snprintf(out_msg, msg_sz, "R%u U%u AP%.1f HP%.0f",
                 w->tactical.round_index, act, w->cold[act].ap, w->hp[act]);
    }
    return cnt;
}

static inline void mk_tac_ui_spawn_tracer(MK_World *w, uint32_t attacker, uint32_t target) {
    float dx = w->px[target] - w->px[attacker];
    float dy = w->py[target] - w->py[attacker];
    float dl = sqrtf(dx * dx + dy * dy);
    if (dl > 0.1f) {
        mk_spawn_entity(w, w->px[attacker] + (dx / dl) * 0.6f,
                        w->py[attacker] + (dy / dl) * 0.6f,
                        w->pz[attacker] + 0.25f,
                        (dx / dl) * 18.0f, (dy / dl) * 18.0f, 0.0f,
                        0.22f, 1.0f, 0.0f, MK_TEAM_PROJECTILE, 0u, MK_MESH_PROJECTILE, 2u);
    }
}

static inline void mk_tac_ui_end_turn_and_ai(MK_World *w, char *out_msg, size_t msg_sz) {
    uint32_t guard = 0u, ai_turns = 0u, ai_acts = 0u;
    if (!w->tactical.active || w->tactical.winner_team != 0u) return;
    if (!mk_tactical_end_turn(w)) return;

    while (w->tactical.winner_team == 0u && guard++ < MK_MAX_TACTICAL_UNITS) {
        uint32_t act = mk_tactical_active_unit(w);
        if (act == UINT32_MAX || w->team[act] == MK_TEAM_SQUAD) break;
        if (w->team[act] == MK_TEAM_ENEMY) {
            ai_acts += (uint32_t)mk_tactical_step_enemy_ai(w, act);
            ai_turns++;
        }
        if (!mk_tactical_end_turn(w)) break;
    }

    if (!out_msg || msg_sz == 0u) return;
    if (w->tactical.winner_team == MK_TEAM_SQUAD) {
        snprintf(out_msg, msg_sz, "VICTORY in R%u! Reset to replay", w->tactical.round_index);
    } else if (w->tactical.winner_team == MK_TEAM_ENEMY) {
        snprintf(out_msg, msg_sz, "DEFEAT in R%u! Reset to replay", w->tactical.round_index);
    } else {
        uint32_t act = mk_tactical_active_unit(w);
        if (ai_turns > 0u) {
            snprintf(out_msg, msg_sz, "R%u U%u AP%.1f | AI %u units/%u acts",
                     w->tactical.round_index, act, (act != UINT32_MAX) ? w->cold[act].ap : 0.0f,
                     ai_turns, ai_acts);
        } else {
            snprintf(out_msg, msg_sz, "R%u U%u AP%.1f HP%.0f",
                     w->tactical.round_index, act,
                     (act != UINT32_MAX) ? w->cold[act].ap : 0.0f,
                     (act != UINT32_MAX) ? w->hp[act] : 0.0f);
        }
    }
}

#endif /* TACTICAL_UI_H */
