# Hardware Profiles & Verified Benchmarks

Each GPU architecture gets a dedicated kernel module under `render/kernels/<family>/` selected automatically from `GL_RENDERER` (or overridden via `--profile` on Linux).

## Standard Benchmark Scene (`BENCH-48L`)

- **Map:** `40×40` 3D compound with elevated sniper platform, bunker walls, low-cover barricades, rubble lane
- **Entities:** `152` active/drawn 3D instanced units + cover shield markers + tracers
- **Lighting:** `48` overlapping live dynamic point lights + directional sun + hemisphere ambient + FoW shroud + ACES tonemap
- **Camera:** `pitch = 0.42 rad`, `distance = 17.5` (high 3D wall/unit overdraw)
- **Timing:** `4` warmup frames + `40` frames with `glFinish()` per frame; must report `err=0x0`

---

## Active Profiles

| Profile | Directory | Target Hardware | Key Hardware Techniques |
|---|---|---|---|
| `GENERIC_FWD` | `render/renderer_gles3.c` | Any GLES 3.0+ GPU | Single-pass forward 48-light baseline (reference & fallback) |
| `MALI_G57` | `render/kernels/mali_g57/` | ARM Mali Valhall (`Mali-G57 MC2`, `fpk`) | Forward+ clustered top-8 light grid using Valhall FPK (beats on-chip PLS on this scene), pure `mediump` FP16 `evalLight`, dummy-slot-0 prepacked `inv_r2`, quartic falloff, VS lighting hoist, FoW shroud early-out (`PLS+G8` retained as reference/high-overdraw option) |
| `AMD_IGPU` | `render/kernels/amd_igpu/` | AMD RDNA 2/3 iGPU (`radeonsi`, `pls=0`) | `highp` Forward+ clustered world-space top-8 light grid, dummy-slot-0 prepacked `inv_r2`, quartic falloff, VS lighting hoist, FoW shroud early-out |

## Verified `BENCH-48L` Results

| GPU Profile | Device / Driver | Resolution | Baseline (`FWD-48L`) | Previous Best | Final Specialized Kernel | Speedup | Draws | GL err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MALI_G57` | ARM Mali-G57 MC2 (`GLES 3.2 v1.r38p1`) | `2276×1080` | `50.5 ms` (19.8 fps) | `18.6 ms` (`PLS+G8`) | **`8.2 ms`** (122 fps, `MALI_FPK` Top-8) | **6.13×** vs FWD (**2.26×** vs `PLS+G8`) | 5 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `1920×1080` | `17.591 ms` (56.8 fps) | `7.871 ms` (`AMD+G8` v1) | **`5.035 ms`** (198.6 fps, `AMD+G8` v2) | **3.49×** vs FWD | 5 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `2276×1080` | `18.785 ms` (53.2 fps) | `8.500 ms` (`AMD+G8` v1) | **`5.381 ms`** (185.8 fps, `AMD+G8` v2) | **3.49×** vs FWD | 5 | `0x0` |

### Mali-G57 MC2 Hypothesis-by-Hypothesis Notes

| Step | Change | Frame Time | Notes |
|---|---|---:|---|
| Baseline | `FWD-48L` (60 live lights) | `50.5 ms` | Brute-force forward |
| Stage 3 | `PLS` / `PLS+G8` (on-chip 12 B/px tile SRAM) | `47.7` / `18.6 ms` | Target: `<= 9.25 ms` (2× vs `PLS+G8`) |
| Ref | `FWD+G8` (`highp` FP32, zero PLS) | `14.9 ms` | Proved Valhall FPK beats PLS clear/read/`invViewProj` |
| H1 | `MALI_FPK`: `mediump` FP16 ALU | `13.7 ms` | `-1.2 ms` vs `highp` |
| H2 | Branchless dummy-slot-0 + `inv_r2` + `col*int` | `12.1 ms` | `-1.6 ms` |
| H3 | Quartic falloff `(1 - d2*inv_r2)^4` (no per-light `rcp`) | `11.3 ms` | `-0.8 ms` |
| H4 | Pure `mediump` FP16 `evalLight` & `uLightPosRad[65]` | `10.1 ms` | `-1.2 ms` |
| H5 | Hoist sRGB→linear, AO, sun/hemi, fog, spec/rim to VS | `8.9 ms` | `-1.2 ms` (crossed 2× target!) |
| H6 | Coherent FoW shroud early-out (`rawFoW <= 0.02`) | **`8.2 ms`** | `-0.7 ms` (**2.26×** vs `PLS+G8`, **6.13×** vs `FWD`) |
| H7 *(reverted)* | `65×2 RGBA16F` `sampler2D` light LUT | `9.3 ms` | `+1.1 ms` regression (Valhall texture pipe bottlenecked) |
| *Probe (not default)* | Top-4 light grid (`G4`, 1 `texelFetch`) | `5.8 ms` | Optional budget tier (`3.19×` vs `PLS+G8`, `8.76×` vs `FWD`); lights 5–8 cost `2.4 ms` |

## Wanted Community Profiles (see GitHub Issues)

- **Qualcomm Adreno 6xx / 7xx** (`render/kernels/adreno/`)
- **Intel N100 / UHD / Arc iGPU** (`render/kernels/intel_uhd/`)
- **Apple Silicon A/M-series TBDR** (Metal imageblock / MoltenVK)
- **Vulkan 1.3/1.4 `local_read` + subgroup compute cull** (`render/renderer_vk.c`)
