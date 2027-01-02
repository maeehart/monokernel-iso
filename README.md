# Monokernel Iso Engine

[![CI](https://github.com/maeehart/monokernel-iso/actions/workflows/ci.yml/badge.svg)](https://github.com/maeehart/monokernel-iso/actions/workflows/ci.yml)

> **Hobby Project:** This is a personal, experimental hobby project built for learning and fun. It is not production software, not affiliated with any employer, and makes no stability or support guarantees. Expect rough edges and rapid iteration.

A hyper-optimized, zero-allocation **3D top-down / angled-camera game engine** foundation in freestanding C99 + OpenGL ES 3.0+, aimed at **phones (mobile TBDR GPUs)** and **low-end PCs (integrated graphics)**.

Built to explore how **persistent monokernel** ideas from GPU LLM inference (eliminating launch overhead, keeping data resident in fast memory, fusing passes) translate to 3D tactical RPGs (think *Wasteland 3*) and real-time top-down action games with full 360° camera rotation.

---

## Screenshots (Live GLES 3.2 Renderer)

Rendered headlessly by `./build/iso_app --headless --shots build` (`153 KB` binary, **5 total draw calls**, **1 static terrain upload** across camera rotations, zero GL errors):

| Tactical 3D (45° yaw, 46° pitch) | Rotated 3D (160° yaw, 41° pitch) |
|---|---|
| ![45 degree tactical view](docs/shot_0_yaw45.png) | ![160 degree rotated view](docs/shot_1_yaw160.png) |

| Low Action Pitch (25° pitch, zoomed in) | Real-Time Skirmish (54 instanced entities, 5 draws) |
|---|---|
| ![Low pitch action view](docs/shot_2_lowpitch.png) | ![Real-time skirmish](docs/shot_3_realtime.png) |

*Features shown:* full 3D orbit/pitch/zoom, raised sniper platform with elevation-aware LoS (sees over lower walls), soft `16 KB` Fog-of-War shroud decoded from 2 KB bitsets, half/full cover shield markers, tracer projectiles, neutral contact shadows, baked corner/contact AO, opt-in camera-following texel-snapped directional sun shadows (`--shadows` / `--shadows-high` / `--shadows-inst`), and ACES filmic tonemapping.

---

## Key Design Ideas

- **Zero heap allocations per frame:** Caller owns a single 64-byte-aligned backing slab (`mk_required_bytes` / `mk_world_init`).
- **Hot/cold SoA split + counting-sort CSR spatial grid:** Movement, collision, neighbor separation, LoS/FoW, and 3D frustum culling run linearly in cache without touching cold RPG fields or chasing linked-list pointers.
- **32-byte 3D GPU instances (zero `mat4` upload bloat):** Each visible entity emits two `vec4`s (`wx, wy, wz, scale`, quantized `yaw_u16` at `0.0055°` precision, `mesh_id`, `flags_team`, `height_q8`, `rgba_tint`, `entity_id`). The vertex shader reconstructs rotation directly.
- **Shared biomechanical animation rig:** Two-bone leg and arm IK, scale-aware distance-locked strides, 360° walk/jog/sprint/strafe/backpedal movement, independent torso aim, calm POI head-look with lowered weapons, deep cover crouch, Ukemi dives, low-cover vaults, and 16 action/idle clips. The same `MK_AnimState` controller drives world entities and overlay-only game characters; see [docs/ANIMATION.md](docs/ANIMATION.md).
- **Measured realism + optimization progress:** Realistic ~7.3-head humanoids, connected torso/arm joints, purposeful architecture, and two CPU/GPU optimization passes. Fresh alternating N100 A/B runs improved median frame time by `8.7%` (Astral opening), `8.5%` (hardest wave), and `13.0%` (Snowball); see [docs/OPTIMIZATION_2026_12_28.md](docs/OPTIMIZATION_2026_12_28.md).
- **Directional cover + detail-preserving color:** Cardinal cover masks, side-specific low-cover penalties, full-cover flanking, and validated lean-out shot origins prevent both omnidirectional protection and shooting through walls. A shared material-aware palette keeps armor, secondary panels, skin, visors, and weapons visually distinct; see [docs/COVER_AND_COLOR.md](docs/COVER_AND_COLOR.md).
- **Unified anti-phantom pause menus:** Shared 0.35 s entry guard, two-step destructive confirmation with a 0.30 s bounce guard, 4 s expiry, visible armed state, and matching modal/touch geometry for phone and TV. See [docs/PAUSE_MENU.md](docs/PAUSE_MENU.md).
- **Dirty-bit cached static 3D terrain mesh + baked AO:** Map tiles, walls, low-cover barricades, and elevation skirts bake corner/contact ambient occlusion directly into sRGB vertex colors (anisotropy-free diagonal flips, `0.00 ms` runtime cost) and only rebuild when `atlas_dirty_bits` flags a change.
- **Fused instanced dispatch (opt-in, monokernel launch collapse):** `MK_RF_MULTI_DRAW` / `iso_app --mdi` uses `GL_EXT_multi_draw_indirect` + `GL_EXT_base_instance` to draw every non-empty mesh bucket with a **single** `glMultiDrawElementsIndirectEXT` call per pass (`baseInstance` selects each bucket's contiguous `MK_Instance` range; per-instance mesh id rides in the existing tint alpha byte — zero ABI change), collapsing the instanced pass from `N` bucket draws to 1 (ASTRAL BREACH `32 → 6` total draws/frame; `BENCH-48L` `10 → 4`, pixel-identical). Measured on the N100 Mesa driver it is **frame-time neutral (submit +0.02–0.03 ms)** because the GPU is fragment-bound and Mesa's indirect submission is not cheaper than 3–6 direct draws, so it is **off by default** and kept for high-draw-overhead mobile drivers / A-B tests; the per-bucket `glDrawElementsInstanced` path is the default.
- **Cached static light-grid base + incremental dynamic merge:** The top-8/top-4 world-space light cluster grid is split into a cached static base (rebuilt only when static lights or terrain change) plus a per-frame merge of moving dynamic lights over only the tiles they touch, restored to the base afterwards. Live dynamic-light churn (`--bench48-live`, 48 fixed + 12 orbiting lights, 128×128 map, N100): **`10.44 ms → 9.83 ms` (`95.8 → 101.7 fps`, `-0.6 ms/frame`)** with `up=1` (one grid upload/frame).
- **Single-pass TBDR-friendly shading + opt-in sun shadows:** No G-buffer DRAM round-trips. Directional sun, sky/ground hemisphere ambient, rim light, tactical grid, soft FoW shroud, aerial haze, and ACES tonemap run in a single fragment pass. Opt-in `MK_RF_SHADOWS` adds a camera-following, texel-snapped, dirty-checked `512×512` `DEPTH_COMPONENT16` (`512 KB`) hardware-PCF directional shadow map (`0.00 ms` when off; skipped on static/rotate-only frames), plus optional `MK_RF_SHADOWS_HIGH` (`1024×1024`) and `MK_RF_SHADOWS_INST` (unit self-shadowing).
- **Zero-alloc stamped A\*, 3D LoS & deterministic tactical UI:** Cold slab arrays after `events` power octile binary-heap A* (`mk_find_path`), 3D elevation-aware LoS (`mk_has_los_3d`), directional cover/flank/high-ground shot previews (`mk_calc_shot_preview`), turn-based AP/attack state, and enemy AI (`mk_tactical_*`) wired directly into X11 & Android via zero-extra-draw-call `MK_MESH_MARKER` overlays (`render/tactical_ui.h`, `mk_renderer_set_overlay()`).
- **Clean C99 ABI:** Easy to embed in Android NDK (`ANativeWindow`), Vulkan 1.3/1.4 (`VK_KHR_dynamic_rendering_local_read`), Rust (`wgpu`/FFI), or WebAssembly.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design rationale, monokernel → mobile TBDR mapping, and notes on why this wasn't written in Rattle. See [docs/KERNEL_STRATEGY.md](docs/KERNEL_STRATEGY.md) for the specialized-kernel audit, the new Intel G4+residual+PCF+fidelity variant, and the target-hardware 120 fps measurement protocol.

---

## Build & Run

Requires a C99 compiler (`gcc`/`clang`), `make`, and OpenGL ES 3.0+ / EGL / X11 dev headers (Debian/Ubuntu: `libgles2-mesa-dev libegl1-mesa-dev libx11-dev`).

```bash
# Build core tests, benchmark, and 3D app
make all

# Run 12 core suites (packing, camera, LoS/FoW, directional cover/lean, parity, A*, tactical AI, replay, projectiles, world + overlay animation, crouch/dive/vault)
make test

# Run AoS vs 3D SoA benchmark + A* / 3D LoS / 4v4 tactical AI micro-benchmarks
make bench

# Render 4 rotated verification frames headlessly (uses EGL 1.5 surfaceless FBO)
LIBGL_ALWAYS_SOFTWARE=1 make shots

# Headless 60-light benchmark & optional flags
./build/iso_app --headless --bench48 --size 1920x1080
./build/iso_app --headless --bench48 --profile mali_g57 --size 1920x1080
./build/iso_app --headless --shots build --shadows-high --shadows-inst

# Launch interactive 3D X11 + EGL window
make run
```

Supported CLI flags: `--headless`, `--bench48` / `--bench48-live` (live dynamic-light churn A/B), `--mdi` (opt-in fused multi-draw), `--shots <dir>`, `--size WxH`, `--pitch <rad>`, `--profile <auto|generic|mali_g57|intel_uhd|amd_igpu>`, `--zpre` / `--no-zpre`, `--top4`, `--shadows`, `--shadows-high`, `--shadows-inst`.

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs on every push and PR:
- `build-and-smoke`: `make -B all test`, headless Mesa `llvmpipe` screenshot generation, and both `--zpre` / `--no-zpre` 7-row `--bench48` smoke checks.
- `android-apk`: JDK 17 + Android SDK 34 + NDK r28 zero-Gradle `make apk` build check with `.so`/APK byte counts logged to the step summary.

### Interactive Controls

| Input | Action |
|---|---|
| `W` `A` `S` `D` | Camera-relative ground pan |
| `Q` / `E` or right-mouse drag | 360° 3D yaw rotation |
| `R` / `F` | 3D pitch tilt |
| Mouse wheel or `+` / `-` | Zoom |
| Hover *(Tactical)* | Preview A* path diamonds & shot hit%/cover/flank/HG in title bar |
| Left-click | Tactical: move along A* path or attack enemy · Action: move & aim |
| `Enter` / `N` *(Tactical)* | End turn & execute enemy AI turns |
| `K` / `BackSpace` *(Tactical)* | Reset tactical skirmish |
| `Space` | Fire tracer projectile toward picked target |
| `Tab` / `M` | Toggle Tactical (turn-based) ↔ Real-Time Action mode |
| `Esc` | Quit |

---

## Baseline Benchmarks (Real Hardware)

`128×128` map, continuous 3D camera orbit + 6-plane frustum culling, single CPU core (`sizeof(MK_Instance)=32B`, `sizeof(MK_EntityAoS)=132B`):

### Budget Android Phone — MediaTek Dimensity 6300 (`MT6835`, ARM64, Android 16)
*NDK r28c, `-O3 -ffast-math`:*

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 1.130 ms (276.0 ns/ent) | 0.851 ms (207.8 ns/ent) | **1.33×** |
| 16,384 | 44.179 ms (2696.5 ns/ent) | 6.603 ms (403.0 ns/ent) | **6.69×** |
| 32,768 | 270.338 ms (8250.1 ns/ent) | 25.042 ms (764.2 ns/ent) | **10.80×** |

**ARM Mali-G57 MC2 live GPU (`OpenGL ES 3.2 v1.r38p1`, `fb_fetch=1 pls=1 aniso=1`, `2388×1080` edge-to-edge, `120 Hz` requested, `err=0x0`, verified on `71d2ead`):**
- **Tactical mode (`MALI_FPK/G8`, 6 lights, live A\* overlay):** Locked **`119.5 fps`** (`120 Hz` display cap), `sim=0.032–0.034 ms`, `submit=0.423–0.477 ms`, `5` draws, `up=0`, `arena=592,704 B` (`579 KiB`, incl. cold A* slab).
- **Previous live toggles (`SHD ON` @ `a635bf0` / `48L` Action @ `0e12e65`):** Tactical w/ `SHD ON` locked **`119.4 fps`** (`draws=5`); Action `48L` locked **`119.5 fps`** (`draws=4`, `err=0x0`).
- **Multi-path `glFinish()` GPU benchmark — `48` static + `12` projectile lights (`60` total) + `152` units @ `2388×1080` (`pitch=0.42`, `zpre=0`, `up=0`, `err=0x0`, `4` warmup + `40` frames):**

| Render Path | GPU Frame Time | Speedup vs `FWD-48L` | Speedup vs `PLS+G8` | Draws | Notes |
|---|---:|---:|---:|---:|---|
| `FWD-48L` (brute-force forward) | 51.8 ms (19.3 fps) | 1.00× | — | 5 | Evaluates all 60 lights per fragment |
| `PLS-48L` (on-chip PLS deferred, 12 B/px) | 49.6 ms (20.2 fps) | 1.04× | — | 7 | Valhall FPK already cuts most overdraw |
| `PLS+G8` (PLS + top-8 cluster grid) | 19.3 ms (51.8 fps) | 2.68× | 1.00× | 7 | Zero G-buffer DRAM; PLS clear/read + `invViewProj` overhead |
| `FWD+G8` (`AMD_IGPU`, pre-`#12` `highp`) | 8.7 ms (114.9 fps) | 5.95× | 2.22× | 5 | Earlier `highp` reference on Mali |
| **`MALI_FPK/G8` (`render/kernels/mali_g57/`, default)** | **7.19 ms (139.1 fps)** | **7.20×** | **2.68×** | **5** | Pure FP16, `uvec4` `unpackHalf2x16`, fused quartic×`inv_d`, `ACES+sqrt`, VS varyings, `evalLightFlat`, FoW early-out, baked AO, cached grid (`sub=0.11 ms`) |
| `MALI_FPK/G8 + SHD` *(opt-in `512` terrain)* | 7.44 ms (134.5 fps) | 6.96× | 2.59× | 5 | Texel-snapped dirty-checked PCF (`+0.25 ms`; `1024×1024` `7.41 ms`, `+inst` `8.01 ms`) |
| `MALI_FPK/G4+RES` *(opt-in low-power tier)* | 5.53 ms (180.8 fps) | 9.36× | 3.49× | 5 | Top-4 + energy-conserving residual RGB row (`p99` seam `73→45`, `sub=0.11 ms`) |

*(Depth prepass measured `7.26 ms` / `+0.07 ms` slower on Mali-G57 MC2 with `draws=10`, so `zpre` stays OFF on Mali. See [docs/HARDWARE_PROFILES.md](docs/HARDWARE_PROFILES.md) for the full H1–H7 + F1–F7 log.)*

- **Cold launch (earlier measurement):** `427 ms`. **Signed debug APK:** **`169 KB`** (`libmonokernel_iso.so`: **`147 KB`**).

| Playable Tactical UI + A\* Path Preview (`2388×1080`, `119.6 fps`) | Opt-In `512×512` PCF Sun Shadows + Baked AO (`SHD ON`) |
|---|---|
| ![Live Tactical UI with gold active beacon, A* path diamonds around cover, and TURN chip on ARM Mali-G57 MC2](docs/phone_mali_g57_tactical_ui.png) | ![Live ARM Mali-G57 MC2 screenshot with opt-in 512x512 hardware-PCF directional sun shadows and baked corner AO](docs/phone_mali_g57_shadows.png) |

| Edge-to-Edge 48-Light Action (`MALI_FPK/G8`) | Stage 3 `PLS+G8` Reference |
|---|---|
| ![Live 48-light Action skirmish at 120 Hz edge-to-edge on ARM Mali-G57 MC2 using MALI_FPK/G8](docs/phone_mali_g57.png) | ![Live 3D on-chip PLS+GRID deferred multi-light scene on ARM Mali-G57 MC2](docs/phone_pls_grid.png) |

### Mini-PC — Intel N100 (`ADL-N` Gen12 / Xe-LP, Linux, Mesa 25.2.8)
*`gcc -O3 -ffast-math -march=native` (`128×128` CPU map):*

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.972 ms | 0.849 ms | 1.15× |
| 16,384 | 11.041 ms | 5.386 ms | **2.05×** |
| 32,768 | 66.770 ms | 15.243 ms | **4.38×** |

**Intel N100 / ADL-N iGPU (`GLES 3.2 Mesa 25.2.8`, `fb_fetch=1 pls=0 aniso=1`, `zpre=1`, `up=0`, `err=0x0`):**
*`BENCH-48L` (`48` static + `12` projectile = `60` total lights, `152` units, `pitch=0.42`, `6` warmup + `40` frames `glFinish`, measured at `0e12e65` — prior to `#8`, `#9`, `#13`–`#18`):*

| Resolution | `FWD-48L` (baseline) | `INTEL+G8` (`zpre=0`) | **`INTEL+G8` (`zpre=1`, default)** | `INTEL+G4` *(opt-in)* | Speedup (`G8` / `G4`) | Draws (`G8`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1920×1080` | 61.422 ms (16.3 fps) | 12.105 ms (82.6 fps) | **5.862 ms (170.6 fps)** | 4.197 ms (238.3 fps) | **10.48×** / 14.64× | 10 |
| `2276×1080` | 65.650 ms (15.2 fps) | 12.958 ms (77.2 fps) | **6.409 ms (156.0 fps)** | 4.675 ms (213.9 fps) | **10.24×** / 14.04× | 10 |

![Intel N100 ADL-N BENCH-48L Forward+ clustered top-8 light grid with Z-prepass](docs/bench_intel_n100.png)

**Current N100 status after dispatch fusion + light-grid base caching (Mesa 25.2.8, `1920×1080`, `zpre=1`, `err=0x0`):**
`BENCH-48L` (static lights): `INTEL+G8` `9.67–9.75 ms` (`102.6–103.4 fps`, `up=0`); `--mdi` reduces draws `10 → 4` and CPU submit is `+0.02–0.03 ms` slower on N100 Mesa, so fused multi-draw stays opt-in. **`--bench48-live`** (48 fixed + 12 orbiting lights, previously full grid rebuild every frame): **`10.39–10.45 ms` (`95.3–96.2 fps`) → `9.75–9.76 ms` (`102.4–102.5 fps`, `up=1`)** — a real **`-0.68 ms` / `+6.9%`** win (default path). `--mdi` reduces draws `32 → 6` in ASTRAL BREACH / `10 → 4` in `BENCH-48L` with pixel-identical screenshots, measured `+0.03 ms` slower on N100 Mesa so kept opt-in. ASTRAL BREACH 1080p default: `9.71–9.78 ms` (`102.2–103.0 fps`).

### Desktop PC — AMD Ryzen 7 7800X3D + Raphael iGPU (Linux, Mesa 26.2)
*`gcc -O3 -ffast-math -march=native` (`9ebfb41`):*

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.434 ms (106.0 ns/ent) | 0.402 ms (98.1 ns/ent) | 1.08× |
| 16,384 | 4.949 ms (302.0 ns/ent) | 2.758 ms (168.3 ns/ent) | **1.79×** |
| 32,768 | 21.507 ms (656.3 ns/ent) | 7.284 ms (222.3 ns/ent) | **2.95×** |

*Tactical CPU micro-benchmarks (Ryzen 7 7800X3D):* A\* `40×40` short `0.35 µs` / medium (`30t`) `13.85 µs` / blocked `68.54 µs`; A\* `128×128` short `0.37 µs` / medium (`80t`) `83.66 µs` / blocked `2.05 ms`; 3D LoS `27.4 ns/ray` (`40×40`) / `121.2 ns/ray` (`128×128`); 4v4 enemy AI `70.76 µs/turn`.

**AMD Raphael iGPU (2-CU integrated GPU, headless GLES 3.2 `radeonsi`, Mesa 26.2.2 ACO, `zpre=1`, `up=0`, `err=0x0`, 3-repeat medians after `#12` FP16):**
- Light scene (6 lights, 7 units, `960×540`, earlier run): `9.39 ms` first frame (incl. terrain build), **`0.91 ms`** steady rotated frame (**~1,100 fps**), `5` draw calls, `err=0x0`.
- **`BENCH-48L` (`48` static + `12` projectile lights = `60` total, `152` units, `pitch=0.42`, `6` warmup + `40` frames `glFinish`):**

| Resolution | `FWD-48L` (baseline) | **`AMD+G8` (`zpre=1`, FP16)** | `AMD+SHD` *(opt-in)* | `AMD+G4+RES` *(opt-in)* | Speedup (`G8` / `SHD` / `G4`) | Draws (`G8`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1920×1080` | 16.730 ms (59.8 fps) | **1.906 ms (524.7 fps)** | 1.977 ms (505.9 fps) | 1.420 ms (704.4 fps) | **8.78×** / 8.46× / 11.79× | 10 |
| `2276×1080` | 17.813 ms (56.1 fps) | **2.111 ms (473.7 fps)** | 2.207 ms (453.1 fps) | 1.585 ms (630.9 fps) | **8.44×** / 8.07× / 11.24× | 10 |

*(`#12` `mediump` FP16 + `vWorldPosM` cut `VGPRS 32→24`, `Code Size 10,340→9,988 B`, `74` `v_pk_*_f16` ops, improving `AMD+G8` by `-3.3–6.1%` across `zpre=0/1` with `mean_abs=0.104/255, p99=1` vs `highp`. With `zpre=0`: `3.817 ms` @ `1080p`, `4.054 ms` @ `2276×1080`. Earlier `8.7 ms` Mali `FWD+G8` row above was measured at `71d2ead` prior to `#12`.)*

*(Quality note on opt-in `G4+RES`: reusing row 1 of `uLightGridTex` for sqrt-encoded residual RGB irradiance of dropped 5th+ lights cuts tile-edge seams vs `G8` from `mean_abs=7.97 / p95=42 / p99=73 / max=204` down to `mean_abs=6.98 / p95=31 / p99=45 / max=160` (`p99 -38%`; `+5.53/255` positive bias vs `G8` from recovering lights 9–60). `G8` remains the default; `G4+RES` is bit-identical whenever `<= 4` lights overlap.)*

![AMD Raphael 2-CU iGPU BENCH-48L Forward+ clustered top-8 light grid with Z-prepass](docs/bench_amd_g8.png)

### Build Android APK (Zero Gradle)

Requires Android SDK build-tools 34, platform 34, NDK r28 (`28.2.13676358`), JDK 11+ (`17` pinned in CI), and `python3`:

```bash
make apk    # outputs build/android/monokernel-iso-debug.apk (~169 KB)
```

*(Touch controls: 1-finger drag orbits/tilts 3D camera, 2-finger pinch/drag zooms & pans. Tactical mode: tap a tile to preview A\* path diamonds (tap again to move), tap an enemy to preview hit%/cover/flank/HG (tap again to fire), tap `TURN` / `RST` to advance enemy AI or replay. Active HUD chips: `FPK`/`PLS+`/`PLS`/`FWD` cycles render path, `6L`/`48L` toggles light count, `G8`/`G4` toggles cluster tier, `SHD` toggles opt-in `512×512` sun shadows, `BENCH` runs the live `glFinish()` GPU benchmark, `TACT`/`ACT` toggles Tactical ↔ Action mode, `ORBIT` toggles auto-rotation, `TURN`/`RST` appears in Tactical mode.)*

---

## Repository Layout

```text
.github/workflows/
  ci.yml              # Headless llvmpipe build/tests/bench + Android ARM64 NDK r28 APK job
core/
  monokernel.h        # Freestanding C99 3D ABI (arena, SoA world, camera, 32B instances, tactical)
  monokernel.c        # Fused SoA + CSR monokernel, orbit/frustum/pick, A*, 3D LoS, tactical AI
render/
  renderer_gles3.h    # Portable GLES 3.0+ renderer interface, profiles, flags & overlay API
  renderer_gles3.c    # Mega VBO/IBO, baked AO terrain, residual G4 grid, texel-snapped shadows
  tactical_ui.h       # Shared X11/Android tactical ray-pick, overlay markers & end-turn AI helpers
  kernels/
    mali_g57/         # ARM Mali-G57 MC2 FPK Forward+ FP16 (G8/G4+RES/SHD/SHDI) + PLS deferred
    intel_uhd/        # Intel Gen12 / Xe-LP Forward+ FP16 (G8/G4+RES/SHD/SHDI) shaders
    amd_igpu/         # AMD RDNA 2/3 iGPU Forward+ clustered (G8/G4+RES/SHD/SHDI) shaders
  platform_app.c      # Interactive X11+EGL tactical/action shell + CLI flags incl. --profile
android/
  AndroidManifest.xml # Fullscreen landscape GLES 3.0 manifest (edge-to-edge API 28+)
  java/.../MainActivity.java  # Zero-Gradle GLSurfaceView + 120 Hz + cutouts + multi-touch + HUD
  jni/android_bridge.c        # JNI bridge into core/ + render/ + GPU A/B bench + tactical UI
  build_apk.sh                # NDK r28 + aapt2 + javac + d8 + zipalign + apksigner (~169 KB APK)
shaders/
  tbdr_deferred.frag  # Reference Vulkan 1.4 local-read single-pass deferred template
  sim_cull_emit.comp  # Reference 3D subgroup compute cull + indirect emit template
tests/
  test_core.c         # 12 suites: physics/camera/AI/replay/projectiles + directional cover, world/overlay animation & crouch/dive/vault
bench/
  bench_core.c        # SoA vs AoS + A* (40x40/128x128) + 3D LoS + 4v4 tactical AI benchmarks
docs/
  HARDWARE_PROFILES.md       # Profile registry & step-by-step verified BENCH-48L results
  shot_*.png                 # Headless GLES 3.2 verification frames
  phone_mali_g57_tactical_ui.png # Live Tactical UI + A* path diamonds + TURN chip
  phone_mali_g57_shadows.png # Live Mali-G57 MC2 frame with opt-in PCF shadows & baked AO
  phone_mali_g57.png         # Live edge-to-edge 2388x1080 ARM Mali-G57 MC2 MALI_FPK/G8 frame
  phone_*.png                # Reference PLS+G8, Tactical & Action screenshots
  bench_amd_g8.png           # AMD Raphael 2-CU iGPU BENCH-48L frame
  bench_intel_n100.png       # Intel N100 / ADL-N iGPU BENCH-48L frame
ARCHITECTURE.md       # Design notes, Rattle evaluation, TBDR mapping, roadmap
CONTRIBUTING.md       # Single-hypothesis benchmark rules & new hardware profile guide
```

*(Note: GLSL templates under `shaders/` are reference files and are not compiled in the default `Makefile` yet.)*

---

## License

[MIT](LICENSE)
