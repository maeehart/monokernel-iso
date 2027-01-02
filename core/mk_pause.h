#ifndef MK_PAUSE_H
#define MK_PAUSE_H

#include <stdint.h>

/*
 * Unified Anti-Phantom-Press Pause Menu Engine (shared across Monokernel Iso games)
 *
 * Guarantees identical, rock-solid pause/restart/quit UX on BOTH TV & Phone:
 *   1. Entry Lockout (0.35s): ignores buffered/stray buttons & stick bumps right
 *      as pause opens (prevents co-op teammates or controller chatter from moving
 *      the cursor or triggering actions on pause entry).
 *   2. Two-Step Armed Confirmation on destructive actions (Restart Map/Sector,
 *      Restart Game, Next Map, Load Save, Quit):
 *        - First press/tap ARMS the button (visual crimson/gold flash + countdown).
 *        - 0.30s bounce lockout prevents phantom double-presses or switch chatter
 *          from immediately confirming.
 *        - Second deliberate press/tap within 4.0s executes the action.
 *        - Moving cursor, pressing B/Back, tapping elsewhere, or letting 4.0s
 *          expire safely disarms without doing anything destructive.
 *   3. Shared modal card + button geometry so HUD renderer and touch/mouse
 *      hit-testing always agree to the pixel.
 */

#define MK_PAUSE_MAX_ITEMS         6
#define MK_PAUSE_ENTRY_GUARD_SEC   0.35f
#define MK_PAUSE_CONFIRM_GUARD_SEC 0.30f
#define MK_PAUSE_CONFIRM_HOLD_SEC  4.00f

typedef enum MkPauseResult {
    MK_PAUSE_NONE     = 0,
    MK_PAUSE_MOVED    = 1, /* Cursor changed */
    MK_PAUSE_ARMED    = 2, /* Destructive item armed, awaiting 2nd press/tap */
    MK_PAUSE_DISARMED = 3, /* Armed confirmation safely cancelled */
    MK_PAUSE_BLOCKED  = 4, /* Phantom / bounce press absorbed by guard timer */
    MK_PAUSE_RESUME   = 5, /* Cancel / Start pressed while unarmed -> resume */
    MK_PAUSE_TRIGGER  = 6  /* Execute *out_action (0..item_count-1) */
} MkPauseResult;

typedef enum MkPauseTone {
    MK_PAUSE_TONE_SAFE    = 0, /* Emerald (RESUME) */
    MK_PAUSE_TONE_WARN    = 1, /* Amber/Gold (RESTART MAP / RESTART GAME) */
    MK_PAUSE_TONE_UTILITY = 2, /* Cyan/Blue (NEXT MAP / SAVE / LOAD) */
    MK_PAUSE_TONE_DANGER  = 3  /* Crimson (QUIT GAME) */
} MkPauseTone;

typedef struct MkPauseMenu {
    int   cursor;
    int   confirm_idx;
    float entry_guard;
    float confirm_guard;
    float confirm_timer;
    float pulse_time;
    int   pending_tap;
    int   pending_disarm;
} MkPauseMenu;

typedef struct MkPauseLayout {
    float sc;
    float card_x, card_y, card_w, card_h;
    float title_y, sub_y, rule_y;
    float btn_x, btn_y0, btn_w, btn_h, btn_step;
    float footer_rule_y, footer_text_y;
    float bar_x, bar_y, bar_w, bar_h;
    int   item_count;
    int   show_exit_footer;
} MkPauseLayout;

static inline void mk_pause_open(MkPauseMenu *m) {
    if (!m) return;
    m->cursor         = 0;
    m->confirm_idx    = -1;
    m->entry_guard    = MK_PAUSE_ENTRY_GUARD_SEC;
    m->confirm_guard  = 0.0f;
    m->confirm_timer  = 0.0f;
    m->pulse_time     = 0.0f;
    m->pending_tap    = -1;
    m->pending_disarm = 0;
}

static inline void mk_pause_reset(MkPauseMenu *m) {
    if (!m) return;
    m->cursor         = 0;
    m->confirm_idx    = -1;
    m->entry_guard    = 0.0f;
    m->confirm_guard  = 0.0f;
    m->confirm_timer  = 0.0f;
    m->pulse_time     = 0.0f;
    m->pending_tap    = -1;
    m->pending_disarm = 0;
}

static inline void mk_pause_queue_tap(MkPauseMenu *m, int idx) {
    if (!m || idx < 0 || idx >= MK_PAUSE_MAX_ITEMS) return;
    m->pending_tap    = idx;
    m->pending_disarm = 0;
}

static inline void mk_pause_queue_disarm(MkPauseMenu *m) {
    if (!m) return;
    if (m->confirm_idx >= 0) m->pending_disarm = 1;
}

static inline int mk_pause_is_armed(const MkPauseMenu *m, int idx) {
    return (m && idx >= 0 && m->confirm_idx == idx) ? 1 : 0;
}

static inline int mk_pause_confirm_ready(const MkPauseMenu *m) {
    return (m && m->confirm_idx >= 0 && m->confirm_guard <= 0.0f) ? 1 : 0;
}

static inline float mk_pause_confirm_frac(const MkPauseMenu *m) {
    if (!m || m->confirm_idx < 0 || m->confirm_timer <= 0.0f) return 0.0f;
    {
        float f = m->confirm_timer / MK_PAUSE_CONFIRM_HOLD_SEC;
        return (f < 0.0f) ? 0.0f : (f > 1.0f ? 1.0f : f);
    }
}

/*
 * Advance pause menu timers and process controller/keyboard/touch input.
 * destructive_mask: bitmask of items requiring 2-step confirmation (1u << idx).
 * Returns MkPauseResult; when MK_PAUSE_TRIGGER, *out_action receives 0..item_count-1.
 */
static inline MkPauseResult mk_pause_step(MkPauseMenu *m, float dt,
                                          int item_count, uint32_t destructive_mask,
                                          int up, int down, int confirm, int cancel, int start,
                                          int *out_action) {
    int tap;
    int disarm_req;

    if (out_action) *out_action = -1;
    if (!m || item_count <= 0) return MK_PAUSE_NONE;
    if (item_count > MK_PAUSE_MAX_ITEMS) item_count = MK_PAUSE_MAX_ITEMS;
    if (m->cursor < 0 || m->cursor >= item_count) m->cursor = 0;

    if (dt < 0.0f) dt = 0.0f;
    if (dt > 0.05f) dt = 0.05f;
    m->pulse_time += dt;

    if (m->entry_guard > 0.0f) {
        m->entry_guard -= dt;
        if (m->entry_guard < 0.0f) m->entry_guard = 0.0f;
    }
    if (m->confirm_guard > 0.0f) {
        m->confirm_guard -= dt;
        if (m->confirm_guard < 0.0f) m->confirm_guard = 0.0f;
    }
    if (m->confirm_idx >= 0) {
        m->confirm_timer -= dt;
        if (m->confirm_timer <= 0.0f) {
            m->confirm_idx   = -1;
            m->confirm_timer = 0.0f;
            m->confirm_guard = 0.0f;
        }
    }

    tap = m->pending_tap;
    disarm_req = m->pending_disarm;
    m->pending_tap = -1;
    m->pending_disarm = 0;

    /* Pause-entry lockout absorbs stray / buffered inputs from active gameplay */
    if (m->entry_guard > 0.0f) {
        if (up || down || confirm || cancel || start || tap >= 0) {
            return MK_PAUSE_BLOCKED;
        }
        return MK_PAUSE_NONE;
    }

    /* Touch/mouse tap outside buttons cancels armed confirmation cleanly */
    if (disarm_req && tap < 0 && m->confirm_idx >= 0) {
        m->confirm_idx   = -1;
        m->confirm_timer = 0.0f;
        m->confirm_guard = 0.0f;
        return MK_PAUSE_DISARMED;
    }

    /* Direct button tap (Phone touch or Desktop mouse click) */
    if (tap >= 0 && tap < item_count) {
        uint32_t bit = (1u << (unsigned)tap);
        if ((destructive_mask & bit) != 0u) {
            if (m->confirm_idx == tap) {
                if (m->confirm_guard > 0.0f) {
                    return MK_PAUSE_BLOCKED;
                }
                m->cursor        = tap;
                m->confirm_idx   = -1;
                m->confirm_timer = 0.0f;
                m->confirm_guard = 0.0f;
                if (out_action) *out_action = tap;
                return MK_PAUSE_TRIGGER;
            }
            m->cursor        = tap;
            m->confirm_idx   = tap;
            m->confirm_guard = MK_PAUSE_CONFIRM_GUARD_SEC;
            m->confirm_timer = MK_PAUSE_CONFIRM_HOLD_SEC;
            return MK_PAUSE_ARMED;
        }
        m->cursor        = tap;
        m->confirm_idx   = -1;
        m->confirm_timer = 0.0f;
        m->confirm_guard = 0.0f;
        if (out_action) *out_action = tap;
        return MK_PAUSE_TRIGGER;
    }

    /* Cursor navigation automatically disarms any pending confirmation */
    if (up) {
        m->cursor        = (m->cursor + item_count - 1) % item_count;
        m->confirm_idx   = -1;
        m->confirm_timer = 0.0f;
        m->confirm_guard = 0.0f;
        return MK_PAUSE_MOVED;
    }
    if (down) {
        m->cursor        = (m->cursor + 1) % item_count;
        m->confirm_idx   = -1;
        m->confirm_timer = 0.0f;
        m->confirm_guard = 0.0f;
        return MK_PAUSE_MOVED;
    }

    /* Cancel (B / Esc / Back) or Start (ignore Back+Start hold combo) */
    if ((cancel && !start) || (start && !cancel)) {
        if (m->confirm_idx >= 0) {
            m->confirm_idx   = -1;
            m->confirm_timer = 0.0f;
            m->confirm_guard = 0.0f;
            return MK_PAUSE_DISARMED;
        }
        return MK_PAUSE_RESUME;
    }

    /* Confirm (A / Enter) */
    if (confirm) {
        uint32_t bit = (1u << (unsigned)m->cursor);
        if ((destructive_mask & bit) != 0u) {
            if (m->confirm_idx == m->cursor) {
                if (m->confirm_guard > 0.0f) {
                    return MK_PAUSE_BLOCKED;
                }
                {
                    int act = m->cursor;
                    m->confirm_idx   = -1;
                    m->confirm_timer = 0.0f;
                    m->confirm_guard = 0.0f;
                    if (out_action) *out_action = act;
                    return MK_PAUSE_TRIGGER;
                }
            }
            m->confirm_idx   = m->cursor;
            m->confirm_guard = MK_PAUSE_CONFIRM_GUARD_SEC;
            m->confirm_timer = MK_PAUSE_CONFIRM_HOLD_SEC;
            return MK_PAUSE_ARMED;
        }
        if (out_action) *out_action = m->cursor;
        return MK_PAUSE_TRIGGER;
    }

    return MK_PAUSE_NONE;
}

static inline MkPauseLayout mk_pause_compute_layout(int vw, int vh, int item_count, int show_exit_footer) {
    MkPauseLayout L;
    float sc = (vh > 0) ? ((float)vh / 540.0f) : 1.0f;
    float bw = 380.0f * sc;
    float bh = (item_count >= 5 ? 42.0f : 48.0f) * sc;
    float gap = (item_count >= 5 ? 8.0f : 10.0f) * sc;
    float header_h = 74.0f * sc;
    float footer_h = show_exit_footer ? (74.0f * sc) : (36.0f * sc);
    float pad_x = 30.0f * sc;
    float pad_bot = 16.0f * sc;
    float btns_h = (float)item_count * bh + (float)(item_count > 1 ? item_count - 1 : 0) * gap;

    L.sc               = sc;
    L.item_count       = item_count;
    L.show_exit_footer = show_exit_footer ? 1 : 0;
    L.card_w           = bw + pad_x * 2.0f;
    L.card_h           = header_h + btns_h + footer_h + pad_bot;
    L.card_x           = ((float)vw - L.card_w) * 0.5f;
    L.card_y           = ((float)vh - L.card_h) * 0.5f;
    L.title_y          = L.card_y + 14.0f * sc;
    L.sub_y            = L.card_y + 44.0f * sc;
    L.rule_y           = L.card_y + 62.0f * sc;
    L.btn_x            = L.card_x + pad_x;
    L.btn_y0           = L.card_y + header_h;
    L.btn_w            = bw;
    L.btn_h            = bh;
    L.btn_step         = bh + gap;
    L.footer_rule_y    = L.btn_y0 + btns_h + 12.0f * sc;
    L.footer_text_y    = L.footer_rule_y + 12.0f * sc;
    L.bar_w            = bw;
    L.bar_h            = 16.0f * sc;
    L.bar_x            = L.btn_x;
    L.bar_y            = L.footer_text_y + 20.0f * sc;
    return L;
}

/* Returns tapped button index (0..item_count-1), or -1 if outside buttons */
static inline int mk_pause_hit_button(const MkPauseLayout *L, float sx, float sy) {
    if (!L) return -1;
    for (int i = 0; i < L->item_count; ++i) {
        float by = L->btn_y0 + (float)i * L->btn_step;
        if (sx >= L->btn_x && sx <= L->btn_x + L->btn_w &&
            sy >= by && sy <= by + L->btn_h) {
            return i;
        }
    }
    return -1;
}

#endif /* MK_PAUSE_H */
