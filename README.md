# Monokernel Iso Engine

> **Hobby Project:** This is a personal, experimental hobby project built for learning and fun. It is not production software, not affiliated with any employer, and makes no stability or support guarantees. Expect rough edges and rapid iteration.

A hyper-optimized, zero-allocation **3D top-down / angled-camera game engine** foundation in freestanding C99 + OpenGL ES 3.0+, aimed at **phones (mobile TBDR GPUs)** and **low-end PCs (integrated graphics)**.

Built to explore how **persistent monokernel** ideas from GPU LLM inference (eliminating launch overhead, keeping data resident in fast memory, fusing passes) translate to 3D tactical RPGs (think *Wasteland 3*) and real-time top-down action games with full 360° camera rotation.

---

## Screenshots (Live GLES 3.2 Renderer)

Rendered headlessly by `./build/iso_app --headless --shots build` (`79 KB` binary, **5 total draw calls**, **1 static terrain upload** across camera rotations, zero GL errors):

| Tactical 3D (45° yaw, 46° pitch) | Rotated 3D (160° yaw, 41° pitch) |
|---|---|
| ![45 degree tactical view](docs/shot_0_yaw45.png) | ![160 degree rotated view](docs/shot_1_yaw160.png) |

| Low Action Pitch (25° pitch, zoomed in) | Real-Time Skirmish (54 instanced entities, 5 draws) |
|---|---|
| ![Low pitch action view](docs/shot_2_lowpitch.png) | ![Real-time skirmish](docs/shot_3_realtime.png) |

*Features shown:* full 3D orbit/pitch/zoom, raised sniper platform with elevation-aware LoS (sees over lower walls), soft `16 KB` Fog-of-War shroud decoded from 2 KB bitsets, half/full cover shield markers, tracer projectiles, neutral contact shadows, and ACES filmic tonemapping.

---

## Key Design Ideas

- **Zero heap allocations per frame:** Caller owns a single 64-byte-aligned backing slab (`mk_required_bytes` / `mk_world_init`).
- **Hot/cold SoA split + counting-sort CSR spatial grid:** Movement, collision, neighbor separation, LoS/FoW, and 3D frustum culling run linearly in cache without touching cold RPG fields or chasing linked-list pointers.
- **32-byte 3D GPU instances (zero `mat4` upload bloat):** Each visible entity emits two `vec4`s (`wx, wy, wz, scale`, quantized `yaw_u16` at `0.0055°` precision, `mesh_id`, `flags_team`, `height_q8`, `rgba_tint`, `entity_id`). The vertex shader reconstructs rotation directly.
- **Dirty-bit cached static 3D terrain mesh:** Map tiles, walls, low-cover barricades, and elevation skirts upload once and only rebuild when `atlas_dirty_bits` flags a change.
- **Single-pass TBDR-friendly shading:** No G-buffer DRAM round-trips. Directional sun, sky/ground hemisphere ambient, rim light, vertical AO, tactical grid, soft FoW shroud, aerial haze, and ACES tonemap run in a single fragment pass.
- **Clean C99 ABI:** Easy to embed in Android NDK (`ANativeWindow`), Vulkan 1.3/1.4 (`VK_KHR_dynamic_rendering_local_read`), Rust (`wgpu`/FFI), or WebAssembly.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design rationale, monokernel → mobile TBDR mapping, and notes on why this wasn't written in Rattle.

---

## Build & Run

Requires a C99 compiler (`gcc`/`clang`), `make`, and OpenGL ES 3.0+ / EGL / X11 dev headers (Debian/Ubuntu: `libgles2-mesa-dev libegl1-mesa-dev libx11-dev`).

```bash
# Build core tests, benchmark, and 3D app
make all

# Run determinism, packing, 3D orbit/pick, elevation LoS/FoW, and SoA==AoS parity tests
make test

# Run apples-to-apples AoS multi-pass vs 3D SoA monokernel benchmark
make bench

# Render 4 rotated verification frames headlessly (uses EGL 1.5 surfaceless FBO)
LIBGL_ALWAYS_SOFTWARE=1 make shots

# Launch interactive 3D X11 + EGL window
make run
```

### Interactive Controls

| Input | Action |
|---|---|
| `W` `A` `S` `D` | Camera-relative ground pan |
| `Q` / `E` or right-mouse drag | 360° 3D yaw rotation |
| `R` / `F` | 3D pitch tilt |
| Mouse wheel or `+` / `-` | Zoom |
| Left-click | 3D ground ray-pick (moves squad leader & updates live FoW) |
| `Space` | Fire tracer projectile toward picked target |
| `Tab` / `M` | Toggle Tactical (turn-based pause) ↔ Real-Time Action mode |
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

**ARM Mali-G57 MC2 live GPU (`OpenGL ES 3.2 v1.r38p1`, `fb_fetch=1 pls=1 aniso=1`, `2276×1080`, `120 Hz` requested, `err=0x0`):**
- **Tactical mode (`MALI_FPK/G8`, 6 lights):** Locked **`119.5 fps`** (`120 Hz` display cap!), `sim=0.032–0.147 ms`, `sub=0.40–2.05 ms` (EAS core dependent), `5` draws, `up=0`, `554 KB` arena.
- **Real-time Action mode (`MALI_FPK/G8`, 48 dynamic lights, 125–140 units):** Locked **`119.5 fps`**, `sim=0.436 ms`, `sub=1.76 ms`, **`4` draw calls**, `up=0` steady (`1` on light spawn), `err=0x0`. Toggling `G8/G4` runs live at **`119.4–119.9 fps`**.
- **5-way `glFinish()` GPU benchmark — `48` static + `12` projectile lights (`60` total) + `152` units @ `2276×1080` (`pitch=0.42`, `zpre=0`, `up=0`, `err=0x0`):**

| Render Path | GPU Frame Time | Speedup vs `FWD-48L` | Speedup vs `PLS+G8` | Draws | Notes |
|---|---:|---:|---:|---:|---|
| `FWD-48L` (brute-force forward) | 50.6 ms (19.8 fps) | 1.00× | — | 5 | Evaluates all 60 lights per fragment |
| `PLS-48L` (on-chip PLS deferred, 12 B/px) | 47.6 ms (21.0 fps) | 1.06× | — | 7 | Valhall FPK already cuts most overdraw |
| `PLS+G8` (PLS + top-8 cluster grid) | 18.4 ms (54.3 fps) | 2.75× | 1.00× | 7 | Zero G-buffer DRAM; PLS clear/read + `invViewProj` overhead |
| `FWD+G8` (`highp` FP32, fused `AMD_IGPU`) | 8.4 ms (119.0 fps) | 6.02× | 2.19× | 5 | `highp` reference on Mali |
| **`MALI_FPK/G8` (`render/kernels/mali_g57/`, default)** | **6.93 ms (144.3 fps)** | **7.31×** | **2.66×** | **5** | Pure FP16, `uvec4` `unpackHalf2x16`, fused quartic×`inv_d`, `ACES+sqrt`, VS varyings, `evalLightFlat`, FoW early-out, cached grid (`sub=0.11 ms`) |
| `MALI_FPK/G4` *(opt-in low-power tier)* | 4.79 ms (208.8 fps) | 10.57× | 3.84× | 5 | True top-4 strongest lights (`sub=0.10 ms`); see seam note below |

*(Depth prepass measured `+0.08–0.16 ms` slower on Mali-G57 MC2 because Valhall FPK already removes occluded fragments in tile SRAM, so `zpre` stays OFF on Mali. See [docs/HARDWARE_PROFILES.md](docs/HARDWARE_PROFILES.md) for the full H1–H7 + F1–F7 log.)*

- **Cold launch:** `427 ms`. **Signed debug APK:** **`137 KB`** (`libmonokernel_iso.so`: **`118 KB`**).

![Live 48-light Action skirmish at 120 Hz on ARM Mali-G57 MC2 using MALI_FPK/G8](docs/phone_mali_g57.png)

| Stage 3 `PLS+G8` Reference | Tactical Mode (Forward Baseline) |
|---|---|
| ![Live 3D on-chip PLS+GRID deferred multi-light scene on ARM Mali-G57 MC2](docs/phone_pls_grid.png) | ![Live 3D tactical mode on ARM Mali-G57 MC2 phone](docs/phone_tactical.png) |

### Mini-PC — Intel N100 (`ADL-N` Gen12 / Xe-LP, Linux, Mesa 25.2.8)
*`gcc -O3 -ffast-math -march=native` (`128×128` CPU map):*

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.972 ms | 0.849 ms | 1.15× |
| 16,384 | 11.041 ms | 5.386 ms | **2.05×** |
| 32,768 | 66.770 ms | 15.243 ms | **4.38×** |

**Intel N100 / ADL-N iGPU (`GLES 3.2 Mesa 25.2.8`, `fb_fetch=1 pls=0 aniso=1`, `zpre=1`, `up=0`, `err=0x0`):**
*`BENCH-48L` (`48` static + `12` projectile = `60` total lights, `152` units, `pitch=0.42`, `6` warmup + `40` frames `glFinish`):*

| Resolution | `FWD-48L` (baseline) | `INTEL+G8` (`zpre=0`) | **`INTEL+G8` (`zpre=1`, default)** | `INTEL+G4` *(opt-in)* | Speedup (`G8` / `G4`) | Draws (`G8`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1920×1080` | 61.422 ms (16.3 fps) | 12.105 ms (82.6 fps) | **5.862 ms (170.6 fps)** | 4.197 ms (238.3 fps) | **10.48×** / 14.64× | 10 |
| `2276×1080` | 65.650 ms (15.2 fps) | 12.958 ms (77.2 fps) | **6.409 ms (156.0 fps)** | 4.675 ms (213.9 fps) | **10.24×** / 14.04× | 10 |

![Intel N100 ADL-N BENCH-48L Forward+ clustered top-8 light grid with Z-prepass](docs/bench_intel_n100.png)

### Desktop PC — AMD Ryzen 7 7800X3D + Raphael iGPU (Linux, Mesa 26.2)
*`gcc -O3 -ffast-math -march=native`:*

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.421 ms (102.8 ns/ent) | 0.386 ms (94.2 ns/ent) | 1.09× |
| 16,384 | 4.645 ms (283.5 ns/ent) | 2.461 ms (150.2 ns/ent) | **1.89×** |
| 32,768 | 19.859 ms (606.1 ns/ent) | 7.076 ms (215.9 ns/ent) | **2.81×** |

**AMD Raphael iGPU (2-CU integrated GPU, headless GLES 3.2 `radeonsi`, Mesa 26.2.2, `zpre=1`, `up=0`, `err=0x0`):**
- Light scene (6 lights, 7 units, `960×540`): `9.39 ms` first frame (incl. terrain build), **`0.91 ms`** steady rotated frame (**~1,100 fps**), `5` draw calls, `err=0x0`.
- **`BENCH-48L` (`48` static + `12` projectile lights = `60` total, `152` units, `pitch=0.42`, `40` frames `glFinish`):**

| Resolution | `FWD-48L` (baseline) | `AMD+G8` (`zpre=0`) | **`AMD+G8` (`zpre=1`, default)** | `AMD+G4` *(opt-in)* | Speedup (`G8` / `G4`) | Draws (`G8`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1920×1080` | 16.985 ms (58.9 fps) | 4.036 ms (247.8 fps) | **1.959 ms (510.5 fps)** | 1.410 ms (709.2 fps) | **8.67×** / 12.05× | 10 |
| `2276×1080` | 18.063 ms (55.4 fps) | 4.260 ms (234.7 fps) | **2.183 ms (458.1 fps)** | 1.586 ms (630.7 fps) | **8.27×** / 11.39× | 10 |

*(Quality note on opt-in `G4`: retaining only the top-4 strongest lights per tile cuts the 60-light stress frame time by another ~28–30%, but introduces visible tile-edge seams where the 5th–8th weakest lights drop at tile borders (`mean_abs=7.93/255`, `p99=72`). `G8` stays the default; `G4` is bit-identical whenever `<= 4` lights overlap.)*

![AMD Raphael 2-CU iGPU BENCH-48L Forward+ clustered top-8 light grid with Z-prepass](docs/bench_amd_g8.png)

### Build Android APK (Zero Gradle)

Requires Android SDK build-tools 34, platform 34, NDK r28 (`28.2.13676358`), JDK 11+, and `python3`:

```bash
make apk    # outputs build/android/monokernel-iso-debug.apk (~137 KB)
```

*(Touch controls: 1-finger drag orbits/tilts 3D camera, 2-finger pinch/drag zooms & pans, tap picks 3D ground to move & fire a tracer. Chips: `PATH` cycles `FWD` / `PLS` / `PLS+G8` / `MALI_FPK`, `LGT` toggles 6 ↔ 48 dynamic lights, `G8/G4` toggles top-8 vs opt-in top-4 light cluster tier, `BENCH` runs the live `glFinish()` GPU benchmark, `MODE` toggles Tactical ↔ Action, `ORBIT` toggles auto-rotation.)*

---

## Repository Layout

```text
core/
  monokernel.h        # Freestanding C99 3D ABI (arena, SoA world, camera, 32B instances)
  monokernel.c        # Fused SoA + CSR monokernel, orbit/frustum/pick math, AoS baseline
render/
  renderer_gles3.h    # Portable GLES 3.0+ renderer interface + MK_GpuProfile + MK_RenderFlags
  renderer_gles3.c    # Mega VBO/IBO, dirty-bit terrain/FoW/grid cache, Z-prepass, profile dispatch
  kernels/
    mali_g57/         # ARM Mali-G57 MC2 FPK Forward+ FP16 (G8/G4) + PLS deferred shaders
    intel_uhd/        # Intel Gen12 / Xe-LP Forward+ FP16 (G8/G4) shaders
    amd_igpu/         # AMD RDNA 2/3 iGPU Forward+ clustered (G8/G4) shaders
  platform_app.c      # Interactive X11+EGL window, --bench48/--pitch/--zpre/--top4, headless shots
android/
  AndroidManifest.xml # Fullscreen landscape GLES 3.0 manifest (edge-to-edge API 28+)
  java/.../MainActivity.java  # Zero-Gradle GLSurfaceView + 120 Hz request + multi-touch + HUD
  jni/android_bridge.c        # JNI bridge into core/ + render/ + GPU A/B bench
  build_apk.sh                # NDK r28 + aapt2 + javac + d8 + zipalign + apksigner (~137 KB APK)
shaders/
  tbdr_deferred.frag  # Reference Vulkan 1.4 local-read single-pass deferred template
  sim_cull_emit.comp  # Reference 3D subgroup compute cull + indirect emit template
tests/
  test_core.c         # Packing, alignment, camera/frustum/pick, LoS, determinism, parity
bench/
  bench_core.c        # Multi-pass AoS vs fused 3D SoA benchmark
docs/
  HARDWARE_PROFILES.md # Profile registry & step-by-step verified BENCH-48L results
  shot_*.png           # Headless GLES 3.2 verification frames
  phone_*.png          # Live ARM Mali-G57 MC2 screenshots
  bench_amd_g8.png     # AMD Raphael 2-CU iGPU BENCH-48L frame
  bench_intel_n100.png # Intel N100 / ADL-N iGPU BENCH-48L frame
ARCHITECTURE.md       # Design notes, Rattle evaluation, TBDR mapping, roadmap
CONTRIBUTING.md       # Single-hypothesis benchmark rules & new hardware profile guide
```

*(Note: GLSL templates under `shaders/` are reference files and are not compiled in the default `Makefile` yet.)*

---

## License

[MIT](LICENSE)
