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
| `MALI_G57` | `render/kernels/mali_g57/` | ARM Mali Valhall (`Mali-G57 MC2`, `fpk`) | Forward+ clustered top-8 light grid using Valhall FPK, pure `mediump` FP16, single `uvec4 uLights[65]` (`unpackHalf2x16`), fused quartic×`inv_d` polynomial, fused `ACES+sqrt` (`lit*rsq(lit²+0.09)`), fused `vAmb+vAlbAo*pSum` varyings, flat-ground `evalLightFlat`, FoW early-out |
| `AMD_IGPU` | `render/kernels/amd_igpu/` | AMD RDNA 2/3 iGPU (`radeonsi`, `pls=0`) | `highp` Forward+ clustered top-8 light grid, single `uvec4 uLights[65]` (`unpackHalf2x16`), fused quartic×`inv_d` polynomial (zero per-light `v_rsq_f32`), fused `ACES+sqrt`, fused `vAmb+vAlbAo*pSum` varyings, flat-ground `evalLightFlat`, FoW early-out |

## Verified `BENCH-48L` Results

| GPU Profile | Device / Driver | Resolution | Baseline (`FWD-48L`) | Stage 3 / v1 | Final Fused Kernel | Speedup | Draws | GL err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MALI_G57` | ARM Mali-G57 MC2 (`GLES 3.2 v1.r38p1`) | `2276×1080` | `50.4 ms` (19.8 fps) | `18.6 ms` (`PLS+G8`) | **`7.1 ms`** (141 fps, `MALI_FPK` Top-8) | **7.07×** vs FWD (**2.60×** vs `PLS+G8`) | 5 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `1920×1080` | `16.735 ms` (59.8 fps) | `7.871 ms` (`AMD+G8` v1) | **`3.959 ms`** (252.6 fps, `AMD+G8` v4) | **4.23×** vs FWD | 5 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU iGPU (`radeonsi, Mesa 26.2.2`) | `2276×1080` | `17.824 ms` (56.1 fps) | `8.500 ms` (`AMD+G8` v1) | **`4.237 ms`** (236.0 fps, `AMD+G8` v4) | **4.21×** vs FWD | 5 | `0x0` |

### Mali-G57 MC2 Hypothesis-by-Hypothesis Notes

| Step | Change | Frame Time | Notes |
|---|---|---:|---|
| Baseline | `FWD-48L` (60 live lights) | `50.5 ms` | Brute-force forward |
| Stage 3 | `PLS` / `PLS+G8` (on-chip 12 B/px tile SRAM) | `47.6` / `18.6 ms` | Stage 3 reference |
| Ref | `FWD+G8` (`highp` FP32, zero PLS) | `14.9 ms` | Proved Valhall FPK beats PLS clear/read/`invViewProj` |
| H1 | `MALI_FPK`: `mediump` FP16 ALU | `13.7 ms` | `-1.2 ms` vs `highp` |
| H2 | Branchless dummy-slot-0 + `inv_r2` + `col*int` | `12.1 ms` | `-1.6 ms` |
| H3 | Quartic falloff `(1 - d2*inv_r2)^4` (no per-light `rcp`) | `11.3 ms` | `-0.8 ms` |
| H4 | Pure `mediump` FP16 `evalLight` & `uLightPosRad[65]` | `10.1 ms` | `-1.2 ms` |
| H5 | Hoist sRGB→linear, AO, sun/hemi, fog, spec/rim to VS | `8.9 ms` | `-1.2 ms` (crossed 2× vs `PLS+G8`) |
| H6 | Coherent FoW shroud early-out (`rawFoW <= 0.02`) | `8.2 ms` | `-0.7 ms` |
| H7 *(reverted)* | `65×2 RGBA16F` `sampler2D` light LUT | `9.3 ms` | `+1.1 ms` (Valhall narrow texture pipe) |
| F1 *(initially neutral)* | Polynomial `att*(0.6+5.5*att)` (no per-light `rsq`) | `8.2 ms` | Hidden behind 16 uniform fetches before F5 |
| F2 | Fuse `ACES+sqrt` → `lit*inversesqrt(lit*lit+0.09)` | `8.0 ms` | `-0.2 ms` (halved tonemap SFU ops) |
| F3 | Fuse VS→FS varyings into `vAmb + vAlbAo*pSum` | `8.1 ms` | Fewer varyings (`14→11`, `17→13` floats) |
| F4 *(reverted)* | `g0.w > 0` sparse-tile early-out | `8.1 ms` | Neutral in dense 60-light scene |
| F5 | Fuse lights into single `uvec4 uLights[65]` (`unpackHalf2x16`) | `7.4 ms` | **`-0.7 ms`**, halved dynamic fetches (`16→8`) & upload bytes |
| F6 | Flat-ground `evalLightFlat` (`max(toL.z,0)`) | `7.3 ms` | `-0.1 ms` inside `vNormal.z > 0.7` |
| F7 *(reverted)* | 64-bit `uvec2` bitfield unpack (`520 B` bank) | `10.5 ms` | `+3.2 ms` (Valhall I2F conversion overhead) |
| **F1b** | **Re-apply F1 polynomial on top of F5+F6** | **`7.1 ms`** | **`-0.2 ms`** once uniform bottleneck cleared (**7.07×** vs FWD, **2.60×** vs `PLS+G8`) |
| *Probe (not default)* | Top-4 light grid (`G4`, 1 `texelFetch`) | `5.8 ms` | Pre-F5 probe (`3.19×` vs `PLS+G8`, `8.76×` vs `FWD`); AMD v3 `G4` = `2.870 ms` (`348.5 fps`) |

### AMD Raphael 2-CU iGPU Progression (`1920×1080` / `2276×1080`)

| Version | Change | `1920×1080` | `2276×1080` | Speedup |
|---|---|---:|---:|---:|
| Baseline | `FWD-48L` | `16.735–17.726 ms` | `17.824–18.831 ms` | 1.00× |
| v1 (`2720c54`) | Forward+ clustered top-8, zero `pow()` | `7.871 ms` (127.0 fps) | `8.500 ms` (117.6 fps) | 2.25× / 2.22× |
| v2 (`3ae5195`) | Dummy-slot-0, quartic, VS hoist, FoW early-out | `5.035 ms` (198.6 fps) | `5.381 ms` (185.8 fps) | 3.49× / 3.49× |
| v3 (`c1091eb`) | Fused `uvec4 uLights[65]`, varyings, `evalLightFlat`, `ACES+sqrt` | `4.231 ms` (236.3 fps) | `4.504 ms` (222.0 fps) | 3.97× / 3.96× |
| **v4 (`27f6f60`)** | **Fused quartic×`inv_d` polynomial (zero `v_rsq_f32`)** | **`3.959 ms` (252.6 fps)** | **`4.237 ms` (236.0 fps)** | **4.23× / 4.21×** |
| *Probe (not default)* | Top-4 (`G4`) on v3 | `2.870 ms` (348.5 fps) | — | 5.82× |

## Wanted Community Profiles (see GitHub Issues)

- **Qualcomm Adreno 6xx / 7xx** (`render/kernels/adreno/`)
- **Intel N100 / UHD / Arc iGPU** (`render/kernels/intel_uhd/`)
- **Apple Silicon A/M-series TBDR** (Metal imageblock / MoltenVK)
- **Vulkan 1.3/1.4 `local_read` + subgroup compute cull** (`render/renderer_vk.c`)
