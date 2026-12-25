# Hardware Profiles & Verified Benchmarks

Each GPU architecture gets a dedicated kernel module under `render/kernels/<family>/` selected automatically from `GL_RENDERER` (or overridden via `--profile <auto|generic|mali_g57|intel_uhd|amd_igpu>` / `mk_renderer_set_profile()`, plus `--zpre`, `--no-zpre`, `--top4`, `--shadows`, `--shadows-high`, `--shadows-inst`, `--pitch`).

## Standard Benchmark Scene (`BENCH-48L`)

- **Map:** `40×40` 3D compound with elevated sniper platform, bunker walls, low-cover barricades, rubble lane
- **Entities:** `152` active/drawn 3D instanced units + cover shield markers + tracers
- **Lighting:** `48` overlapping live dynamic point lights + directional sun + hemisphere ambient + FoW shroud + ACES tonemap
- **Camera:** `pitch = 0.42 rad`, `distance = 17.5` (high 3D wall/unit overdraw)
- **Timing:** `4` warmup (Android) / `6` warmup (Linux) + `40` frames with `glFinish()` per frame; must report `err=0x0`

---

## Active Profiles

| Profile | Directory | Target Hardware | Key Hardware Techniques |
|---|---|---|---|
| `GENERIC_FWD` | `render/renderer_gles3.c` | Any GLES 3.0+ GPU | Single-pass forward 48-light baseline (reference & fallback) |
| `MALI_G57` | `render/kernels/mali_g57/` | ARM Mali Valhall (`Mali-G57 MC2`, `fpk`) | Forward+ clustered `G8`/`G4` using Valhall FPK (`zpre=0`), pure `mediump` FP16, single `uvec4 uLights[65]` (`unpackHalf2x16`), fused quartic×`inv_d` polynomial, fused `ACES+sqrt` (`lit*rsq(lit²+0.09)`), fused `vAmb+vAlbAo*pSum` varyings, `evalLightFlat`, FoW early-out, baked AO, opt-in `512×512` PCF sun shadows, dirty-checked FoW/shadows & cached light-grid |
| `INTEL_UHD` | `render/kernels/intel_uhd/` | Intel Gen12 / Xe-LP (`N100 ADL-N`, `UHD`, `Iris Xe`) | Forward+ clustered `G8`/`G4` + **auto Z-only depth prepass** (`zpre=1`), pure `mediump` FP16 (2× throughput on Gen12), single `uvec4 uLights[65]`, fused quartic×`inv_d` polynomial, fused `ACES+sqrt`, `evalLightFlat`, FoW early-out, baked AO, opt-in `512×512` PCF sun shadows, cached light-grid |
| `AMD_IGPU` | `render/kernels/amd_igpu/` | AMD RDNA 2/3 iGPU (`radeonsi`, `pls=0`) | `mediump` FP16 Forward+ clustered `G8`/`G4+RES` (`v_pk_*_f16`, `VGPRS 32→24`, `highp` `vWorldXY`/`uMapSize`/`vShadCoord`) + **auto Z-only depth prepass** (`zpre=1`), single `uvec4 uLights[65]`, fused quartic×`inv_d` polynomial, fused `ACES+sqrt`, fused varyings, `evalLightFlat`, FoW early-out, baked AO, opt-in PCF sun shadows, cached light-grid |

## Verified `BENCH-48L` Results

| GPU Profile | Device / Driver | Resolution | Baseline (`FWD-48L`) | Final Default (`G8`) | Opt-in `SHD` | Opt-in `G4` | Speedup (`G8` / `SHD` / `G4`) | Draws | GL err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MALI_G57` | ARM Mali-G57 MC2 (`GLES 3.2 v1.r38p1`, `71d2ead`) | `2388×1080` | `51.8 ms` (19.3 fps) | **`7.19 ms`** (139.1 fps, `zpre=0`) | `7.44 ms` (`+0.25`) | `5.53 ms` (180.8 fps, `G4+RES`) | **7.20×** / 6.96× / 9.36× (**2.68×** vs `PLS+G8 19.3 ms`) | 5 | `0x0` |
| `INTEL_UHD` | Intel N100 / ADL-N (`Mesa 25.2.8`, `0e12e65`*) | `1920×1080` | `61.422 ms` (16.3 fps) | **`5.862 ms`** (170.6 fps, `zpre=1`) | *(untested)* | `4.197 ms` (238.3 fps) | **10.48×** / — / 14.64× | 10 | `0x0` |
| `INTEL_UHD` | Intel N100 / ADL-N (`Mesa 25.2.8`, `0e12e65`*) | `2276×1080` | `65.650 ms` (15.2 fps) | **`6.409 ms`** (156.0 fps, `zpre=1`) | *(untested)* | `4.675 ms` (213.9 fps) | **10.24×** / — / 14.04× | 10 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU (`radeonsi, Mesa 26.2.2`, `#12` FP16) | `1920×1080` | `16.730 ms` (59.8 fps) | **`1.906 ms`** (524.7 fps, `zpre=1`) | `1.977 ms` (`+0.071`) | `1.420 ms` (704.4 fps, `G4+RES`) | **8.78×** / 8.46× / 11.79× | 10 | `0x0` |
| `AMD_IGPU` | AMD Raphael 2-CU (`radeonsi, Mesa 26.2.2`, `#12` FP16) | `2276×1080` | `17.813 ms` (56.1 fps) | **`2.111 ms`** (473.7 fps, `zpre=1`) | `2.207 ms` (`+0.096`) | `1.585 ms` (630.9 fps, `G4+RES`) | **8.44×** / 8.07× / 11.24× | 10 | `0x0` |

*\*Intel N100 was measured at `0e12e65`, before `#8`, `#9`, and `#13`–`#18`.*

*(Software smoke check via CI / Mesa `llvmpipe` 22.3.6 @ `640×360`, `zpre=1`: `FWD-48L 20.962 ms`, `AMD+G8 7.783 ms`, `INTEL+G8 9.740 ms`, `AMD+G4 7.110 ms`, `INTEL+G4 8.118 ms`, `AMD+SHD 7.939 ms`, `INTL+SHD 9.785 ms`, all `7/7` `err=0x0`.)*

### Mali-G57 MC2 Hypothesis-by-Hypothesis Notes

| Step | Change | Frame Time | Notes |
|---|---|---:|---|
| Baseline | `FWD-48L` (60 live lights, `2276×1080`) | `50.5 ms` | Brute-force forward |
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
| Grid cache (`0e12e65`) | Dirty-checked FoW + cached `build_light_grid()` | `6.93 ms` | `sub 0.30→0.11 ms`, `7.31×` vs FWD (`2276×1080`) |
| *Opt-in tier (`2cc6ffa`)* | `MALI_FPK/G4` (true top-4 strongest lights) | `4.79 ms` | `208.8 fps`, `sub=0.10 ms`, `10.57×` vs FWD (`2276×1080`) |
| Cutouts (`4cf0846`) | Edge-to-edge `2388×1080` (`+4.9%` pixels) + active chips | `7.06–7.16 ms` | Eliminated left punch-hole letterbox bar |
| Baked AO (`30f9c3c`) | Corner/contact AO in terrain vertex colors | `0.00 ms` delta | Zero runtime cost (`2388×1080`) |
| Sun shadows (`a635bf0`) | Opt-in `512×512` `DEPTH_COMPONENT16` PCF (`MK_RF_SHADOWS`) | `7.47 ms` (`+0.31`) | `0.00 ms` when off; live Tactical `119.4 fps` |
| **Latest (`7d95de0`)** | **Cold A* / tactical combat slab (`arena=592,704 B`)** | **`7.05 ms`** | `MALI_ZPRE 7.25`, `MALI_G4 4.95`, `MALI_SHD 7.27`, **7.40×** vs `FWD 52.2 ms`, **2.72×** vs `PLS+G8 19.2 ms` (`2388×1080`) |
| Tactical UI (`53d287d`) | `mk_renderer_set_overlay()` A\* path & target reticle | `7.09 ms` | `draws=5`, live `119.5 fps` (`markers 2→7`) |
| Snapped SHD (`8e41842`) | Texel-snapped frustum + `1K` / `+inst` shadow tiers | `6.98 ms` (`G8`) | `SHD 7.20`, `SHD1K 7.24`, `SHDI 7.92`, `SHD1KI 7.87 ms` |
| **`G4+RES` (`71d2ead`)** | **Residual RGB row 1 (`p99` `73→45`, `-38%`)** | **`7.19 ms` / `5.53 ms` (`G4+RES`)** | `G4+RES` `+0.65 ms` (narrow tex pipe); still `9.36×` vs `FWD 51.8`, `-23%` vs `G8` |

### Intel N100 / ADL-N Progression (`1920×1080` / `2276×1080`)

| Version | Change | `1920×1080` | `2276×1080` | Speedup |
|---|---|---:|---:|---:|
| Baseline | `FWD-48L` | `61.422–61.605 ms` | `65.650–65.749 ms` | 1.00× |
| v1 (`dc6b0f3`) | `INTEL_UHD` FP16 + `uvec4` + poly + `ACES+sqrt` | `12.517 ms` (79.9 fps) | `13.044 ms` (76.7 fps) | 4.92× / 5.04× |
| *Probe (reverted)* | Dual `mediump vec4[]` vs `uvec4` | `14.799 ms` | — | `+2.28 ms` slower (`uvec4` wins!) |
| Dirty uploads (`26dc11a`) | Skip redundant FoW & light-grid `glTexSubImage2D` | `12.272 ms` (81.5 fps) | `12.968 ms` (77.1 fps) | 5.01× / 5.07× |
| Z-prepass (`d1c4657`) | Auto `MK_RF_DEPTH_PREPASS` (`draws 5→10`, `p=0.25`: `6.142 ms`) | `6.327 ms` (158.1 fps) | `7.196 ms` (139.0 fps) | 9.72× / 9.13× |
| **Grid cache (`0e12e65`*)** | **Skip CPU `build_light_grid()` for static lights** | **`5.862 ms` (170.6 fps)** | **`6.409 ms` (156.0 fps)** | **10.48× / 10.24×** |
| *Opt-in tier (`2cc6ffa`)* | `INTEL+G4` (true top-4 strongest lights) | `4.197 ms` (238.3 fps) | `4.675 ms` (213.9 fps) | 14.64× / 14.04× |

### AMD Raphael 2-CU iGPU Progression (`1920×1080` / `2276×1080`)

| Version | Change | `1920×1080` | `2276×1080` | Speedup |
|---|---|---:|---:|---:|
| Baseline | `FWD-48L` | `16.721–17.726 ms` | `17.803–18.831 ms` | 1.00× |
| v1 (`2720c54`) | Forward+ clustered top-8, zero `pow()` | `7.871 ms` (127.0 fps) | `8.500 ms` (117.6 fps) | 2.25× / 2.22× |
| v2 (`3ae5195`) | Dummy-slot-0, quartic, VS hoist, FoW early-out | `5.035 ms` (198.6 fps) | `5.381 ms` (185.8 fps) | 3.49× / 3.49× |
| v3 (`c1091eb`) | Fused `uvec4 uLights[65]`, varyings, `evalLightFlat`, `ACES+sqrt` | `4.231 ms` (236.3 fps) | `4.504 ms` (222.0 fps) | 3.97× / 3.96× |
| v4 (`27f6f60`) | Fused quartic×`inv_d` polynomial (zero `v_rsq_f32`) | `3.959 ms` (252.6 fps) | `4.237 ms` (236.0 fps) | 4.23× / 4.21× |
| Z-prepass (`d1c4657`) | Auto `MK_RF_DEPTH_PREPASS` (`draws 5→10`, `p=0.25`: `1.861 ms`) | `2.036 ms` (491.0 fps) | `2.225 ms` (449.5 fps) | 8.46× / 8.23× |
| Grid cache (`0e12e65`) | Skip CPU `build_light_grid()` for static lights | `1.959 ms` (510.5 fps) | `2.183 ms` (458.1 fps) | 8.67× / 8.27× |
| Baked AO + `SHD` (`a635bf0`) | Baked corner AO (`0.00 ms`) + opt-in `512×512` PCF (`+0.06–0.08 ms`) | `1.985 ms` (`SHD`) | `2.220 ms` (`SHD`) | 8.42× / 8.02× |
| Cold A* slab (`7d95de0`) | Cold A* / tactical slab verified (`G8` / `G4`, `INTEL+G8`: `1.905`/`2.116 ms`) | `1.920 ms` / `1.381 ms` | `2.137 ms` / `1.547 ms` | 8.71× / 8.33× |
| Snapped SHD (`8e41842`) | `SHD1K` `2.038`/`2.265`, `SHDI` `2.080`/`2.321`, `SHD1KI` `2.098`/`2.341 ms` | `1.966 ms` (`G8`) | `2.191 ms` (`G8`) | 8.73× / 8.34× |
| `G4+RES` (`71d2ead`) | Residual RGB row 1 (`p99` `73→45`, `--profile mali_g57`: `4.110 ms` `zpre=0`) | `1.965 ms` / `1.456 ms` (`G4+RES`) | `2.189 ms` / `1.649 ms` (`G4+RES`) | 8.74× / 8.35× |
| **`#12` FP16** | **`mediump` ALU + `vWorldPosM` (`v_pk_*_f16`, `VGPRS 32→24`, `zpre=0`: `3.817`/`4.054 ms`)** | **`1.906 ms` / `1.420 ms`** | **`2.111 ms` / `1.585 ms`** | **8.78× / 8.44×** |

*(Note: `G8` vs `G4+RES` visual check on the 60-light stress scene improved from `mean_abs=7.97 / p95=42 / p99=73 / max=204` down to `mean_abs=6.98 / p95=31 / p99=45 / max=160` (`+5.53/255` positive bias vs `G8` from recovering dropped lights 9–60). `G8` remains the default.)*

## Monokernel Dispatch Fusion + Static Light-Grid Base Cache (Stage 3.6, Intel N100)

Device: Intel N100 / ADL-N Gen12 Xe-LP, `GLES 3.2 Mesa 25.2.8`, `1920×1080`, `zpre=1`, `err=0x0`.
Scene: `BENCH-48L` (`48` static + `12` dynamic/projectile = `60` lights, `152` instances, `pitch=0.42`, `6` warmup + `40` frames `glFinish`).

| Hypothesis / change | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| Fuse instanced mesh buckets into one `glMultiDrawElementsIndirectEXT` call (`--mdi`, opt-in; per-instance mesh id in tint alpha) | Draw calls / frame (`BENCH-48L`, `zpre=1`) | `10` | **`4`** | `-6` draws |
| same (ASTRAL BREACH 1080p `--headless --bench`) | Draw calls / frame | `32` | **`6`** | `-26` draws |
| same (interleaved A/B, 3 repeats, `INTEL+G8`) | Frame time / CPU submit | `9.906–9.948 ms` / `0.185–0.202 ms` | `9.943–9.975 ms` / `0.216–0.224 ms` | `+0.03 ms` frame / `+0.02–0.03 ms` submit — **kept opt-in (`MK_RF_MULTI_DRAW`)** |
| Cache static light-grid base + merge only moving dynamic lights (`--bench48-live`, 12 lights orbiting every frame, `up=1`, default path) | Frame time / fps | `10.391–10.488 ms` (`95.3–96.2 fps`) | **`9.755–9.763 ms` (`102.4–102.5 fps`)** | **`-0.68 ms` (`+6.9%`, +6.6 fps)** |
| Core tick: hoist cold projectile `owner_id` / `damage` reads out of 3×3 neighbor loop | `bench_core` 32,768 entities | `14.95 ms` | `14.59 ms` | `-0.36 ms` (noise-level; semantics identical) |

Notes: `--bench48-live` is the new dynamic-light churn mode (`--bench48` remains the static-light reference) and the light-grid base cache (`-0.68 ms / +6.9%`) is enabled by default. `glMultiDrawElementsIndirectEXT` (`--mdi` / `MK_RF_MULTI_DRAW`) requires `GL_EXT_multi_draw_indirect` + `GL_EXT_base_instance`, cuts draw calls `10→4` / `32→6`, is pixel-identical, and is opt-in because it measured frame-time neutral (`+0.02–0.03 ms` submit) on the fragment-bound N100 Mesa driver; measure on Mali/Adreno before enabling by default. The fused light grid is uploaded once per frame when dynamic lights move (`up=1`); untouched tiles are never re-evaluated.

## Intel G4+Residual+PCF+Fidelity Variant (Stage 3.7)

A dedicated Intel program pair now combines top-4 residual lighting, PCF shadows, and the profile-local fidelity grade. This fixes the previous behavior where selecting G4 disabled shadows. Astral Breach enables it only for `MK_PROFILE_INTEL_UHD`; `--g8` remains the comparison path and `--profile intel_uhd` forces it for testing.

Validation completed in the Debian jail: strict C99 builds, `test_core`, `test_astral`, and forced-profile software-GL renders all pass with `err=0x0`. G4/G8 images are intentionally different because residual lighting and the fidelity grade alter the image. **No N100 fps claim is made from llvmpipe.** See `KERNEL_STRATEGY.md` for the required interleaved target-hardware A/B and the <8.33 ms/frame threshold for 120 fps. Blockworld/Astral Breach was active on the TV during this revision, so no target-hardware benchmark was run.

## Native N100 A/B (2026-12-24, Mesa 25.2.8, 1920×1080)

Other game processes were paused during measurement and resumed afterward. All rows completed with `err=0x0`.

| Scenario | G8 median | G4+residual median | Outcome |
|---|---:|---:|---|
| `iso_app --bench48-live`, static Intel | 9.311 ms (107.4 fps) | **7.744 ms (129.1 fps)** | **>120 fps** |
| `iso_app --bench48-live`, moving-light Intel | 9.568 ms (104.5 fps) | **7.999 ms (125.0 fps)** | **>120 fps** |
| Astral opening, default G4+PCF+fidelity vs `--g8` | 10.114 ms (98.9 fps) | **8.540 ms (117.1 fps)** | Improved, but below 120 fps |
| Astral sector 10 wave 3, full FoW reveal | 10.270 ms (97.4 fps) | **8.889 ms (112.5 fps)** | Improved, but below 120 fps |

The engine clears the 120 fps target. Astral retains a 0.207 ms opening-scene gap and a 0.556 ms hardest-wave gap. Next candidates are minimap terrain caching and half-rate dynamic shadow updates, followed by the same interleaved A/B. Full benchmark commands and notes are in `KERNEL_STRATEGY.md`.

## Native N100 optimization pass 4 (2026-12-25)

- Minimap is now an RGBA texture with a dedicated shader, cached background/border, live markers, sector invalidation, and hash/upload work every fourth frame. One minimap flush replaced per-tile rectangles and the extra background flush.
- Dynamic shadows reuse the last valid map on two of every three frames by default. `--half-shadow-rate` and `--full-shadow-rate` remain available; terrain changes and simulation reset force immediate rebuilds.
- Alien separation uses a current-position CSR grid. LoS is cached for four frames, and open-floor movement avoids duplicate wall queries.
- `AB_PHASE` now reports simulation, submission, HUD, and GPU wait. `--benchmark-invulnerable` prevents squad wipes from skewing stress results.

| Scenario | Previous optimized | New default | Outcome |
|---|---:|---:|---|
| Opening, direct A/B | 8.403 ms (119.0 fps) | **8.300 ms (120.5 fps)** | **>120 fps** |
| Opening, invulnerable | 8.410 ms (118.9 fps) | **8.301 ms (120.5 fps)** | **>120 fps** |
| Sector 10 wave 3, direct A/B | 8.574 ms (116.6 fps) | **8.458 ms (118.2 fps)** | Below 120 fps |
| Sector 10 wave 3, invulnerable | 8.562 ms (116.8 fps) | **8.471 ms (118.0 fps)** | 0.138 ms above threshold |
| Hardest wave, no minimap | — | **8.371 ms (119.5 fps)** | 0.038 ms above threshold |
| Hardest wave, no shadows | — | **7.945 ms (125.9 fps)** | Shadow cost remains significant |

GPU wait dominates the remaining frame time. Disabling shadows saves about 0.61 ms opening and 0.53 ms hardest; residual minimap cost is about 0.08–0.10 ms. CSR separation did not materially reduce simulation time, so further AI profiling should target movement and LoS rather than pair counting alone. All rows completed with `err=0x0`, and Pac-Man was resumed after benchmarking.

## Wanted Community Profiles & Open Optimization Issues

- **Qualcomm Adreno 6xx / 7xx** (`render/kernels/adreno/`, Issue `#3`)
- **Apple Silicon A/M-series TBDR** (Metal imageblock / MoltenVK, Issue `#5`)
- **Vulkan 1.3/1.4 `local_read` + subgroup compute cull** (`render/renderer_vk.c`, Issue `#6`)
- **Instanced mesh animation parity** on `amd_igpu` / `mali_g57` kernels (`MK_INST_ANIM_GLSL` currently linked on `intel_uhd`, generic and PLS paths only)
