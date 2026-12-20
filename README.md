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

## Baseline Benchmark

Single CPU core (Ryzen 9 3950X, `gcc -O3 -ffast-math -march=native`), `128×128` map, continuous 3D camera orbit + 6-plane frustum culling (`sizeof(MK_Instance)=32B`, `sizeof(MK_EntityAoS)=132B`):

| Entities | Multi-Pass AoS | 3D SoA Monokernel | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.590 ms (144.0 ns/ent) | 0.590 ms (144.0 ns/ent) | 1.00× |
| 16,384 | 5.706 ms (348.3 ns/ent) | 3.218 ms (196.4 ns/ent) | **1.77×** |
| 32,768 | 22.486 ms (686.2 ns/ent) | 9.475 ms (289.2 ns/ent) | **2.37×** |

Compiled binary sizes (`-O2`): `iso_app` **79 KB**, `test_core` **42 KB**, `bench_core` **39 KB**.

---

## Repository Layout

```text
core/
  monokernel.h        # Freestanding C99 3D ABI (arena, SoA world, camera, 32B instances)
  monokernel.c        # Fused SoA + CSR monokernel, orbit/frustum/pick math, AoS baseline
render/
  renderer_gles3.h    # Portable GLES 3.0+ renderer interface
  renderer_gles3.c    # Mega VBO/IBO, dirty-bit terrain cache, single-pass lighting & FoW
  platform_app.c      # Interactive X11+EGL window and headless EGL 1.5 FBO screenshot mode
shaders/
  tbdr_deferred.frag  # Reference Vulkan 1.4 local-read single-pass deferred template
  sim_cull_emit.comp  # Reference 3D subgroup compute cull + indirect emit template
tests/
  test_core.c         # Packing, alignment, camera/frustum/pick, LoS, determinism, parity
bench/
  bench_core.c        # Multi-pass AoS vs fused 3D SoA benchmark
docs/
  shot_*.png          # Headless GLES 3.2 rendered verification frames
ARCHITECTURE.md       # Design notes, Rattle evaluation, TBDR mapping, roadmap
```

*(Note: GLSL templates under `shaders/` are reference files and are not compiled in the default `Makefile` yet.)*

---

## License

[MIT](LICENSE)
