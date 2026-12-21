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
| `MALI_G57` | `render/kernels/mali_g57/` | ARM Mali Valhall (`Mali-G57 MC2`, `fpk`) | Forward+ clustered `G8`/`G4` using Valhall FPK (`zpre=0`), pure `mediump` FP16, single `uvec4 uLights[65]` (`unpackHalf2x16`), fused quartic×`inv_d` polynomial, fused `ACES+sqrt` (`lit*rsq(lit²+0.09)`), fused `vAmb+vAlbAo*pSum` varyings, `evalLightFlat`, FoW early-out, dirty-checked FoW & cached light-grid |
| `INTEL_UHD` | `render/kernels/intel_uhd/` | Intel Gen12 / Xe-LP (`N100 ADL-N`, `UHD`, `Iris Xe`) | Forward+ clustered `G8`/`G4` + **auto Z-only depth prepass** (`zpre=1`), pure `mediump` FP16 (2× throughput on Gen12), single `uvec4 uLights[65]`, fused quartic×`inv_d` polynomial, fused `ACES+sqrt`, `evalLightFlat`, FoW early-out, cached light-grid |
| `AMD_IGPU` | `render/kernels/amd_igpu/` | AMD RDNA 2/3 iGPU (`radeonsi`, `pls=0`) | `highp` Forward+ clustered `G8`/`G4` + **auto Z-only depth prepass** (`zpre=1`), single `uvec4 uLights[65]`, fused quartic×`inv_d` polynomial (zero per-light `v_rsq_f32`), fused `ACES+sqrt`, fused varyings, `evalLightFlat`, FoW early-out, cached light-grid |

## Verified `BENCH-48L` Results

| GPU Profile | Device / Driver | Resolution | Baseline (`FWD-48L`) | Stage 3 / v1 | Final Default (`G8`) | Opt-in `G4` | Speedup (`G8` / `G4`) | Draws | GL err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MALI_G57` | ARM Mali-G57 MC2 (`GLES 3.2 v1.r38p1`) | `2276×1080` | `50.6 ms` (19.8 fps) | `18.4 ms` (`PLS+G8`) | **`6.93 ms`** (144.3 fps, `zpre=0`) | `4.79 ms` (208.8 fps) | **7.31×** / 10.57× (**2.66×** vs `PLS+G8`) | 5 | `0x0` |
| `INTEL_UHD` | Intel N100 / ADL-N (`Mesa 25.2.8`) | `1920×1080` | `61.422 ms` (16.3 fps) | `12.517 ms` (`zpre=0`) | **`5.862 ms`** (170.6 fps, `zpre=1`) | `4.197 ms` (238.3 fps) | **10.48×** / 14.64× | 10 | `0x0` |
| `INTEL_UHD` | Intel N100 / ADL-N (`Mesa 25.2.8`) | `2276×1080` | `65.650 ms` (15.2 fps) | `13.044 ms` (`zpre=0`) | **`6.409 ms`** (156.0 fps, `zpre=1`) | `4.675 ms` (213.9 fps) | **10.24×** / 14.04× | 10 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU (`radeonsi, Mesa 26.2.2`) | `1920×1080` | `16.985 ms` (58.9 fps) | `7.871 ms` (`v1`, `zpre=0`) | **`1.959 ms`** (510.5 fps, `zpre=1`) | `1.410 ms` (709.2 fps) | **8.67×** / 12.05× | 10 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU (`radeonsi, Mesa 26.2.2`) | `2276×1080` | `18.063 ms` (55.4 fps) | `8.500 ms` (`v1`, `zpre=0`) | **`2.183 ms`** (458.1 fps, `zpre=1`) | `1.586 ms` (630.7 fps) | **8.27×** / 11.39× | 10 | `0x0` |

### Mali-G57 MC2 Hypothesis-by-Hypothesis Notes

| Step | Change | Frame Time | Notes |
|---|---|---:|---|
| Baseline | `FWD-48L` (60 live lights) | `50.5 ms` | Brute-force forward |
| Stage 3 | `PLS` / `PLS+G8` (on-chip 12 B/px tile SRAM) | `47.6` / `18.6 ms` | Stage 3 reference |
| Ref | `FWD+G8` (`highp` FP32, zero PLS) | `14.9 ms` | Proved Valhall FPK beats PLS clear/read/`invViewProj` |
| H1–H6 | `MALI_FPK`: FP16, dummy-slot-0, quartic, VS hoist, FoW early-out | `8.2 ms` | `-6.7 ms` combined |
| H7 *(reverted)* | `65×2 RGBA16F` `sampler2D` light LUT | `9.3 ms` | `+1.1 ms` (Valhall narrow texture pipe) |
| F1 *(initially neutral)* | Polynomial `att*(0.6+5.5*att)` (no per-light `rsq`) | `8.2 ms` | Hidden behind 16 uniform fetches before F5 |
| F2–F3 | Fuse `ACES+sqrt`, fuse VS→FS varyings | `8.0–8.1 ms` | Halved tonemap SFU ops, fewer varyings |
| F4 *(reverted)* | `g0.w > 0` sparse-tile early-out | `8.1 ms` | Neutral in dense 60-light scene |
| F5 | Fuse lights into single `uvec4 uLights[65]` (`unpackHalf2x16`) | `7.4 ms` | **`-0.7 ms`**, halved dynamic fetches (`16→8`) & upload bytes |
| F6 | Flat-ground `evalLightFlat` (`max(toL.z,0)`) | `7.3 ms` | `-0.1 ms` inside `vNormal.z > 0.7` |
| F7 *(reverted)* | 64-bit `uvec2` bitfield unpack (`520 B` bank) | `10.5 ms` | `+3.2 ms` (Valhall I2F conversion overhead) |
| F1b (`fc7a485`) | Re-apply F1 polynomial on top of F5+F6 | `7.1 ms` | `-0.2 ms` once uniform bottleneck cleared |
| Z-prepass *(off)* | `MK_RF_DEPTH_PREPASS` (`draws 5→10`) | `7.15 ms` | `+0.16 ms` slower — Valhall FPK already removes opaque overdraw |
| Inst-first *(reverted)* | Draw instanced meshes before terrain | `7.07 ms` | Neutral vs `6.99 ms` terrain-first |
| **Grid cache (`0e12e65`)** | **Dirty-checked FoW + cached `build_light_grid()`** | **`6.93 ms`** | **`sub 0.30→0.11 ms`**, **7.31×** vs FWD, **2.66×** vs `PLS+G8` |
| *Opt-in tier (`2cc6ffa`)* | `MALI_FPK/G4` (true top-4 strongest lights) | `4.79 ms` | `208.8 fps`, `sub=0.10 ms`, `10.57×` vs FWD |

### Intel N100 / ADL-N Progression (`1920×1080` / `2276×1080`)

| Version | Change | `1920×1080` | `2276×1080` | Speedup |
|---|---|---:|---:|---:|
| Baseline | `FWD-48L` | `61.422–61.605 ms` | `65.650–65.749 ms` | 1.00× |
| v1 (`dc6b0f3`) | `INTEL_UHD` FP16 + `uvec4` + poly + `ACES+sqrt` | `12.517 ms` (79.9 fps) | `13.044 ms` (76.7 fps) | 4.92× / 5.04× |
| *Probe (reverted)* | Dual `mediump vec4[]` vs `uvec4` | `14.799 ms` | — | `+2.28 ms` slower (`uvec4` wins!) |
| Dirty uploads (`26dc11a`) | Skip redundant FoW & light-grid `glTexSubImage2D` | `12.272 ms` (81.5 fps) | `12.968 ms` (77.1 fps) | 5.01× / 5.07× |
| Z-prepass (`d1c4657`) | Auto `MK_RF_DEPTH_PREPASS` (`draws 5→10`, `p=0.25`: `6.142 ms`) | `6.327 ms` (158.1 fps) | `7.196 ms` (139.0 fps) | 9.72× / 9.13× |
| **Grid cache (`0e12e65`)** | **Skip CPU `build_light_grid()` for static lights** | **`5.862 ms` (170.6 fps)** | **`6.409 ms` (156.0 fps)** | **10.48× / 10.24×** |
| *Opt-in tier (`2cc6ffa`)* | `INTEL+G4` (true top-4 strongest lights) | `4.197 ms` (238.3 fps) | `4.675 ms` (213.9 fps) | 14.64× / 14.04× |

### AMD Raphael 2-CU iGPU Progression (`1920×1080` / `2276×1080`)

| Version | Change | `1920×1080` | `2276×1080` | Speedup |
|---|---|---:|---:|---:|
| Baseline | `FWD-48L` | `16.735–17.726 ms` | `17.824–18.831 ms` | 1.00× |
| v1 (`2720c54`) | Forward+ clustered top-8, zero `pow()` | `7.871 ms` (127.0 fps) | `8.500 ms` (117.6 fps) | 2.25× / 2.22× |
| v2 (`3ae5195`) | Dummy-slot-0, quartic, VS hoist, FoW early-out | `5.035 ms` (198.6 fps) | `5.381 ms` (185.8 fps) | 3.49× / 3.49× |
| v3 (`c1091eb`) | Fused `uvec4 uLights[65]`, varyings, `evalLightFlat`, `ACES+sqrt` | `4.231 ms` (236.3 fps) | `4.504 ms` (222.0 fps) | 3.97× / 3.96× |
| v4 (`27f6f60`) | Fused quartic×`inv_d` polynomial (zero `v_rsq_f32`) | `3.959 ms` (252.6 fps) | `4.237 ms` (236.0 fps) | 4.23× / 4.21× |
| Z-prepass (`d1c4657`) | Auto `MK_RF_DEPTH_PREPASS` (`draws 5→10`, `p=0.25`: `1.861 ms`) | `2.036 ms` (491.0 fps) | `2.225 ms` (449.5 fps) | 8.46× / 8.23× |
| **Grid cache (`0e12e65`)** | **Skip CPU `build_light_grid()` for static lights** | **`1.959 ms` (510.5 fps)** | **`2.183 ms` (458.1 fps)** | **8.67× / 8.27×** |
| *Opt-in tier (`2cc6ffa`)* | `AMD+G4` (true top-4 strongest lights) | `1.410 ms` (709.2 fps) | `1.586 ms` (630.7 fps) | 12.05× / 11.39× |

*(Note: `G8` vs `G4` visual check on the 60-light stress scene measured `mean_abs=7.93/255`, `p99=72.0` on both AMD and Intel — visible tile-edge seams where the 5th–8th weakest lights drop at tile borders. `G8` remains the default.)*

## Wanted Community Profiles (see GitHub Issues)

- **Qualcomm Adreno 6xx / 7xx** (`render/kernels/adreno/`, Issue `#3`)
- **Apple Silicon A/M-series TBDR** (Metal imageblock / MoltenVK, Issue `#5`)
- **Vulkan 1.3/1.4 `local_read` + subgroup compute cull** (`render/renderer_vk.c`, Issue `#6`)
