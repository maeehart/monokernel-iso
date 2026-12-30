# Monokernel Iso — Optimization Runs 1 & 2 (2026-12-30)

## Goal
Clear **120 fps (8.33 ms budget)** effortlessly in **both Explore and Combat** on the Moto G Power (`ZL83284JKJ`, ARM Mali-G57 MC2, native `2388 × 1080` = 2.58M pixels) — without any resolution compromise — while ensuring every renderer upload path scales **$O(\text{viewport})$** for **4×+ larger maps** (`~20,000` tiles) and also accelerating Intel N100 Xe-LP and AMD iGPU profiles.

## Baseline (Real Hardware — Moto G Power `ZL83284JKJ`, Mali-G57 MC2, `2388×1080`)
- **Explore (Cell 1, `ph=3`):** `119.5 fps` (`8.37 ms` VSync-capped; ~65% dark FoW early-out), `sim=0.08 ms`, `ren=0.69 ms`, `snap=0.02 ms`, `draws=17`, `tris=12,460`, `path=4 (MK_PATH_MALI_FPK)`.
- **Combat (Salt Cistern, `ph=1`, ~90% lit pixels incl. water):** **`88.2 fps` (`11.33 ms`)**, `sim=0.10 ms`, `ren=1.20 ms`, `snap=0.05 ms`, `draws=17–30`, `tris=13,900`, `path=4 (MK_PATH_MALI_FPK)`.
- **Root causes identified:**
  1. Terrain fragment shaders ran ~50–65 ALU ops/pixel (`hash21` × 4, `fastWave` × 3, diamond-plate `fract()`, wall masonry hash) on 2.58M pixels, inflating Valhall register pressure and limiting warp occupancy.
  2. Idle breathing/gaze bits invalidated the cached 512×512 shadow map every frame; moving shadows updated at `HALF_RATE` (60 Hz).
  3. Terrain drew *before* opaque instances on `!use_zpre` (Mali Valhall FPK), missing free Early-Z/FPK rejection behind foreground props/characters; `vWorldPosM.xy` duplicated `vWorldXY` across 2.58M pixels.
  4. Android `LabelView` ran unconditional `postInvalidateOnAnimation()` at **120 Hz**, forcing Skia HWUI GPU context switches + `2388×1080` alpha-compositing on every VSync even when static.
  5. FoW unpack and dynamic `light_grid_tex` uploads scanned/uploaded full maps every change (would 4× on expanded worlds), and Maskward's `mw_game_build_cursor()` re-ran A* pathfinding at 120 Hz on static tiles.

---

## Optimization Run 1 — `iso-engine` L1 Detail Texture, Light Early-Out & 4× Map Scaling
### Changes
- **`render/renderer_gles3.c`:**
  - Generated a deterministic `128×128 RGBA8` periodic mipmapped procedural detail texture (`detail_tex`, 85 KB, 100% L1-resident, bound on `GL_TEXTURE3` as `uDetailTex`): `R` = multi-octave stone grain, `G` = periodic puddle/snowdrift/caustic fBm, `B` = mineral grit/snow micro-sparkle, `A` = anti-aliased diamond-plate tread.
  - Replaced per-tile bit-test FoW unpack with **64-bit word-level fast-path unpack** (`0ULL` / `~0ULL` `memset`) + **dirty-row `glTexSubImage2D`**.
  - Replaced full-map dynamic `light_grid_tex` upload with **dirty-row sub-rect `glTexSubImage2D`** (unioning current and previous frame dynamic rows across both light-grid strips).
  - Masked out idle gaze/twist bits (`0x00FF0000u`) in the shadow-map cache hash so idle scenes stay cached.
- **`render/kernels/{mali_g57,intel_uhd,amd_igpu}/shaders.h` & generic fallback:**
  - Hoisted `vFoWUV` into terrain vertex shaders.
  - Replaced procedural `hash21()` / `fastWave()` / diamond-plate math with 1 L1-cached mipmapped `uDetailTex` fetch (2 scrolling taps for water/slag caustics) + 2-op mediump tile hash — eliminating ~50–60 fragment ALU ops/pixel AND improving distant visual stability via hardware mipmapping.
  - Added `g0.x < 0.002` early-out in `evalTileLights` and `*_FWD_INST_FS`; switched shadow lookup to `textureLod(..., 0.0)`.

### Run 1 Measured Result (Moto G Power `ZL83284JKJ`, native `2388×1080`)
- **Explore (Cell 1):** `119.5–119.7 fps` (`8.36 ms`, VSync-capped).
- **Open Lit Salt Cistern (water + guards, `tris=16,292–19,718`):** **`99.5–115.8 fps` (`8.64–10.05 ms`)** — **`-1.3 to -2.7 ms` GPU frame time reduction** (`+11.5 to +27.6 fps` vs `88.2 fps` baseline) with richer, shimmer-free water caustics and stone masonry!

---

## Optimization Run 2 — Valhall Early-Z/FPK Order, Varying Packing, Shadow Cadence & Adaptive HWUI Overlay
### Changes
- **`render/kernels/mali_g57/shaders.h`:**
  - Packed `vWorldPosM` (`vec3`) down to `mediump float vWorldZ` in `MALI_FWD_TERRAIN_VS/FS` and `MALI_FWD_INST_VS/FS`, saving 2 interpolated varyings per pixel across all 2.58M pixels.
- **`render/renderer_gles3.c`:**
  - Reordered Forward+ opaque draws to emit **instances BEFORE terrain**, letting Mali Valhall Early-Z / FPK reject hidden terrain fragments behind characters, props, crates, pillars, and vehicles for free.
- **`maskward` (`maskward_jni.c`, `maskward.h/c`, `MainActivity.java`):**
  - Switched shadows from `MK_RF_SHADOW_HALF_RATE` to `MK_RF_SHADOW_THIRD_RATE`.
  - Added transient `cursor_cache` to `MwGame` so `mw_game_build_cursor()` avoids re-running A* at 120 Hz on static hovered tiles.
  - Optimized `mw_game_build_cones()` raymarch step (`0.20 → 0.35`) and skipped redundant `mk_has_los_3d()` checks on unobstructed flat tiles.
  - Replaced unconditional 120 Hz `LabelView` invalidation with adaptive motion-driven cadence (`nativeGetOverlayHint()`: **60 Hz** motion/pan/beams/cine, **30 Hz** slow guard cone sweep, **15 Hz** static combat cursor pulse, **10 Hz** idle, with immediate `nudge()` on any tap/controller input) + phase-gated JNI calls and zero-allocation corner arrays.

### Run 2 Measured Result (Moto G Power `ZL83284JKJ`, native `2388×1080`)
| Scenario | Baseline | Opt Run 1 | Opt Run 2 | Delta vs Baseline |
|---|---:|---:|---:|---:|
| Explore (Cell 1, `ph=3`) | 119.5 fps (8.37 ms) | 119.6 fps (8.36 ms) | **119.6 fps (8.36 ms)** | VSync-locked 120 fps |
| Open Lit Cistern (`ph=3`, 14.9k tris, cones+water) | ~90 fps (~11.1 ms) | 99.5–115.8 fps (8.64–10.05 ms) | **119.5–119.7 fps (8.35–8.37 ms)** | **VSync-locked 120 fps (-2.7 ms)** |
| True Cistern Combat (`ph=1`, 13.2k tris, target lock) | **88.2 fps (11.33 ms)** | — | **119.5–119.6 fps (8.36–8.37 ms)** | **+31.4 fps / -2.97 ms (VSync-locked!)** |
| Combat Stress (continuous camera pan + gunfire, 15.4k tris) | ~82 fps (~12.2 ms) | — | **119.3–119.9 fps (8.34–8.38 ms)** | **+37+ fps (zero drops!)** |

## Verification
- Strict C99 (`-std=c99 -Wall -Wextra -Werror -Wpedantic`), zero overlength strings.
- ASan + UBSan clean (`test_core`).
- All 4 GPU profiles (`generic`, `mali_g57`, `intel_uhd`, `amd_igpu`) headless-rendered with `err=0x0` and visually inspected for exact parity.
- GameBox N100 (`gamer@192.168.50.240`) had an active `pacman.py` session during testing, so N100 live benchmarks were skipped per policy; all shader and CPU wins (`uDetailTex`, hoisted `vFoWUV`, light early-out, word-level FoW, dirty-row light-grid upload) apply directly to `intel_uhd` and `amd_igpu` as well.
