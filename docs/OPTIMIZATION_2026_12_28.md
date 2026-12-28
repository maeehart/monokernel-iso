# Humanoid Realism and Optimization — 2026-12-28

## Progress completed

- `ac44df4`: realistic ~7.3-head humanoids and purposeful `MK_TSTYLE_*` architecture.
- `631bc46`: welded two-bone arm IK, solid torso joints, deep cover crouch, crouched combat, Ukemi dive, and low-cover vaulting.
- `f16b236`: pre-armor torso/arm detailing, calm POI head-look with lowered weapons, and two CPU/GPU optimization passes.
- Maskward `v0.19.0`: fixed the game-side POI logic to use measured animation displacement because exploration is position-driven and `world.vx/vy` can remain zero. Added a regression proving that a POI behind a moving character does not override forward look direction.

Optimization work includes cheaper animation math, word-level FoW dirty checks, reduced shadow/prepass work, terrain chunk culling, vertex-shader fidelity work, branchless water effects, tile-coherent light-prefix early-out, and deferred offscreen animation updates for large crowds.

## Verification

- Strict C99 builds and all engine, Maskward, Astral Breach, and Snowball tests pass.
- ASan/UBSan passes for all four projects.
- Generic, Mali G57, Intel UHD, and AMD iGPU headless profiles report `err=0x0`.
- All six Maskward biomes, seven Astral scenes, and four Snowball scenes render successfully.
- Phone close-ups show connected shoulders/arms and a lowered weapon near a POI; Cell 1 remains about `119 fps`.

## Fresh Intel N100 A/B

The currently installed baseline was compared with the new binaries in two alternating passes. Only the launcher was running; no game was paused or interrupted. This measures the combined realism/gameplay/optimization progress, not an isolated single-patch speedup. Two passes are a spot check, not a statistically rigorous benchmark; the hardest scene was especially variable.

| Scenario | Baseline median | New median | Frame-time delta | Baseline FPS | New FPS |
|---|---:|---:|---:|---:|---:|
| Astral opening | 8.834 ms | 8.063 ms | **-8.7%** | 113.2 | 124.0 |
| Astral sector 10 wave 3, full reveal | 9.143 ms | 8.367 ms | **-8.5%** | 109.5 | 119.5 |
| Snowball | 8.732 ms | 7.601 ms | **-13.0%** | 114.5 | 131.6 |

Individual runs:

- Astral opening: baseline `8.819 / 8.848 ms`, new `8.111 / 8.015 ms`.
- Astral hardest: baseline `8.940 / 9.347 ms`, new `8.242 / 8.491 ms`.
- Snowball: baseline `8.731 / 8.734 ms`, new `7.572 / 7.629 ms`.

Baseline installed hashes:
- Astral: `eb8b180732d4ce6008717d04f11b775dfc5e6e9fef610c84ebc12953948b6ba5`
- Snowball: `d4c4c81f72e0929d85fe306951cceef20ea61df6c27b08fc77a09abbd382d923`

New binary hashes:
- Astral: `0a76f8c8ead5a64e70923752234fa00719c63393ab7d5cc96eb29fd4aef5e9ba`
- Snowball: `a1f719756a5dd964ca1964388b12a65220fc332b516cc9d760992a9160bf03be`

The new build is faster in all three scenarios. Astral's hardest-scenario median is approximately `119.5 fps`, just below 120, so no unconditional 120 fps claim is made for that scene.
