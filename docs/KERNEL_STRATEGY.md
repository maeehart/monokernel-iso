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

- Strict C99 builds and `test_core` / `test_astral` pass in the Debian jail.
- Forced `MK_PROFILE_INTEL_UHD` software-GL renders complete with `err=0x0`.
- G4 versus G8 forced-profile screenshots are intentionally **not pixel-identical**: residual lighting and the G4-only fidelity grade change the image. This is a visual-quality change, not a parity-only optimization. An independent read-only review also prompted the sun/shadow gating, fallback, and `textureLod` fixes above.
- llvmpipe timings are **not** evidence of N100 frame rate. No `>120 fps` claim is made without a target-hardware A/B.

## Required target-hardware A/B before claiming 120 fps

Run only when no game or stream is using the N100 GPU:

1. Use the same binary, map, wave, camera, resolution, light count, and controller state.
2. Record `GL_RENDERER`, `GL_VERSION`, draws, lights, instances, and `err`.
3. Compare default Intel G4+residual+PCF+fidelity against `--g8`, with at least five interleaved repetitions and medians.
4. Run both `iso_app --bench48-live` and Astral Breach `--headless --bench` at 1920×1080, then repeat the hardest wave with all enemies visible.
5. Target **< 8.33 ms/frame for 120 fps** and **< 16.67 ms/frame for 60 fps**. Report regressions as well as wins.

At the time of this audit, Blockworld/Astral Breach was active on the TV, so no target-hardware benchmark was run and the TV session was left untouched.
