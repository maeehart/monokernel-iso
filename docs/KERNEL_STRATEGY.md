# Specialized Kernel Strategy & Current Audit

Date: 2026-12-24

## Design reference

The MI325X/MI300X vLLM mono-kernel work favors **fusing many launches into a small number of specialized kernels**, keeping intermediate data resident, and reading shared data fewer times. For this engine, that does **not** mean putting every feature into one generic uber-shader. It means:

1. A bounded fused CPU simulation tick.
2. Small, packed producer/consumer buffers between CPU and GPU.
3. Hardware-specific, deliberately large shader kernels for the actual target GPU.
4. Cached static work and incremental updates for moving work.
5. Measurements on the target silicon before calling an optimization a win.

## Current implementation

| Idea | Current implementation | Assessment |
|---|---|---|
| Fuse simulation work | `mk_step_fused_soa()` combines movement, collision, cover, LoS/FoW, CSR grid, combat, culling, and 32-byte instance emission. | Followed |
| Minimize dispatch/launch overhead | Specialized Forward+ paths; optional `MK_RF_MULTI_DRAW` fuses mesh buckets into one indirect call. | Followed, but multi-draw is **opt-in**: N100 Mesa measured it frame-time neutral/slightly slower |
| Keep intermediates resident | Single-pass Forward+, Mali on-chip PLS, packed light grid, VS limb animation from `height_q8`, no CPU skinning | Followed; Vulkan `local_read` is still a reference path |
| Read shared data fewer times | Dirty terrain/FoW/shadow caches, cached static light-grid base, incremental dynamic-light merge, hoisted cold projectile metadata | Followed |
| Specialized big kernels per hardware | `mali_g57/`, `intel_uhd/`, `amd_igpu/` profile kernels; new Intel **G4+residual+PCF+fidelity** program variant | Followed for current targets; Adreno/Apple remain open |
| Precision specialization | FP16/mediump ALU and packed half2 light fetches on supported profiles; highp retained for coordinates/shadows | Mostly followed; animation is not yet linked into AMD/Mali instanced kernels |
| Bounded persistent work | No infinite GPU megakernel; deterministic bounded CPU tick and per-frame GLES passes | Followed by design for TBDR/watchdog safety |
| Producer/consumer GPU handoff | CPU tick -> packed `MK_Instance` -> VS reconstruction -> single-pass FS | Partial: `sim_cull_emit.comp` remains optional/reference for very high entity counts |

## Intel fidelity/throughput variant added in this revision

`render/kernels/intel_uhd/shaders.h` now contains a dedicated fidelity function in the Intel profile itself:

- sun- and shadow-gated Fresnel rim response (no duplicate specular lobe and no rim on unlit surfaces);
- restrained filmic color grading, enabled only in the G4 path so `--g8` is a meaningful comparison;
- one hash evaluation removed from the floor material path;
- a cheaper brushed-metal variation and one fewer normalize per fragment.
- `textureLod` shadow sampling and mediump light-grid fetches for driver portability.

`render/renderer_gles3.c` now compiles a separate **G4 + residual + PCF shadow** Intel program pair. Previously, selecting G4 disabled shadows. The new selection logic chooses the G4+shadow programs when available, while preserving the older G8/shadow and per-bucket fallback paths. If the specialized variant is unavailable, selection falls back to complete G8+shadow **before** constructing the light grid, avoiding a layout mismatch. A temporary build with both G4+shadow programs disabled verified this fallback with `err=0x0`.

Astral Breach enables this variant only for `MK_PROFILE_INTEL_UHD`. `--g8` selects the eight-light comparison path, and `--profile intel_uhd` forces the profile for testing. Other GPU profiles retain their previous defaults.

## Evidence and limits

- Strict C99 builds and `test_core` / `test_astral` pass in the Debian jail and natively on the N100.
- Forced `MK_PROFILE_INTEL_UHD` software-GL renders complete with `err=0x0`.
- G4 versus G8 forced-profile screenshots are intentionally **not pixel-identical**: residual lighting and the G4-only fidelity grade change the image. This is a visual-quality change, not a parity-only optimization. An independent read-only review also prompted the sun/shadow gating, fallback, and `textureLod` fixes above.
- llvmpipe timings are **not** evidence of N100 frame rate. The numbers below come from a native N100 A/B with other game processes paused.

## Native N100 A/B result (2026-12-24)

Device: Intel N100 / ADL-N, `OpenGL ES 3.2 Mesa 25.2.8-0ubuntu0.24.04.4`, 1920×1080, `err=0x0` throughout. Pac-Man and the launcher were paused with `SIGSTOP` and resumed with `SIGCONT`; Pac-Man was confirmed running afterward.

| Benchmark | G8 median | G4+residual median | Result |
|---|---:|---:|---|
| `iso_app --bench48-live`, static `INTEL` row | 9.311 ms (107.4 fps) | **7.744 ms (129.1 fps)** | **>120 fps**, 16.8% less frame time |
| `iso_app --bench48-live`, moving-light `LIVI` row | 9.568 ms (104.5 fps) | **7.999 ms (125.0 fps)** | **>120 fps**, 16.4% less frame time |
| Astral opening, default G4+PCF+fidelity vs `--g8` | 10.114 ms (98.9 fps) | **8.540 ms (117.1 fps)** | 15.6% less frame time; still 0.207 ms above the 120 fps threshold |
| Astral sector 10 wave 3, full FoW reveal, default vs `--g8` | 10.270 ms (97.4 fps) | **8.889 ms (112.5 fps)** | 13.5% less frame time; still 0.556 ms above the threshold |

The engine therefore clears 120 fps in both engine tests. Astral Breach improves substantially but does **not yet** clear 120 fps in either game scenario. Full FoW reveal still uses normal camera-frustum culling; it is not a claim that every enemy is drawn.

## Optimization pass 4 result (2026-12-25)

Implemented and measured:

- RGBA texture-cached minimap with a dedicated shader, background/border in the texture, live dynamic markers, sector-change invalidation, and hash/upload work limited to every fourth frame. A single minimap flush replaced the former per-tile rectangle submission and extra background flush.
- Dynamic shadow reuse on every third frame by default, with `--half-shadow-rate` and `--full-shadow-rate` comparisons. Terrain generation changes and simulation reset force an immediate rebuild, preventing stale cross-sector shadows.
- Current-position CSR neighbor grid for alien separation, four-frame LoS caching, and open-floor fast paths that avoid duplicate wall queries.
- `AB_PHASE` timers for simulation, render submission, HUD, and GPU wait, plus `--benchmark-invulnerable` for stable absolute stress runs.

Native N100 medians after these changes:

| Scenario | Previous optimized build | New default | Result |
|---|---:|---:|---|
| Opening, direct A/B | 8.403 ms (119.0 fps) | **8.300 ms (120.5 fps)** | **Opening now exceeds 120 fps** |
| Opening, invulnerable | 8.410 ms (118.9 fps) | **8.301 ms (120.5 fps)** | **Opening exceeds 120 fps** |
| Sector 10 wave 3, direct A/B | 8.574 ms (116.6 fps) | **8.458 ms (118.2 fps)** | Improved, still below 120 fps |
| Sector 10 wave 3, invulnerable | 8.562 ms (116.8 fps) | **8.471 ms (118.0 fps)** | 0.138 ms above the threshold |
| Hardest wave, no minimap | — | **8.371 ms (119.5 fps)** | Only 0.038 ms above the threshold |
| Hardest wave, no shadows | — | **7.945 ms (125.9 fps)** | Shows the remaining shadow cost |

Phase medians for the new default are approximately `sim=0.381`, `submit=0.286`, `hud=0.186`, `gpu_wait=7.444 ms` opening and `sim=1.238`, `submit=0.517`, `hud=0.150`, `gpu_wait=6.565 ms` hardest. GPU completion is therefore the dominant remaining cost. Dynamic shadows account for roughly **0.61 ms opening / 0.53 ms hardest** when disabled entirely; the residual minimap cost is about **0.08–0.10 ms**. CSR separation was retained for scalability but did not materially reduce simulation time, so further AI work should profile movement and LoS rather than pair counting alone.

Pac-Man was resumed after every benchmark pause and confirmed running. All native rows completed with `err=0x0`.
